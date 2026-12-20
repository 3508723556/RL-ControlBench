"""FastAPI dashboard and JSON API (optional ``[web]`` extra)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .. import __version__
from ..controllers import ALL_ALGORITHMS
from ..envs import ENV_REGISTRY
from ..evaluation.metrics import METRIC_SPECS
from ..evaluation.runner import run_experiment
from ..presets import build_demo_config
from .dashboard import INDEX_HTML

_ALLOWED_PREFIXES = ("report.", "plots/", "summary.csv", "episodes.csv", "manifest.json", "config.resolved.json")


class DemoRequest(BaseModel):
    seeds: int = Field(default=3, ge=1, le=10)
    name: str | None = Field(default=None, max_length=80)


def _safe_run_dir(root: Path, run_id: str) -> Path:
    if not run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
        raise ValueError("invalid run id")
    candidate = (root / run_id).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError("invalid run id")
    return candidate


def create_app(results_root: str | Path | None = None):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import FileResponse, HTMLResponse
    except ImportError as exc:
        raise ImportError(
            "FastAPI is not installed. Install extras with: pip install -e '.[web]'"
        ) from exc

    root = Path(results_root or os.environ.get("RLCB_RESULTS_DIR", "runs")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="RL-ControlBench", version=__version__)

    def list_runs() -> list[dict[str, Any]]:
        runs = []
        for directory in sorted(root.iterdir(), reverse=True):
            manifest_path = directory / "manifest.json"
            if not directory.is_dir() or not manifest_path.exists():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            runs.append(
                {
                    "id": directory.name,
                    "experiment": manifest.get("experiment"),
                    "created_utc": manifest.get("created_utc"),
                    "n_episodes": manifest.get("n_episodes", 0),
                    "has_report": (directory / "report.html").exists(),
                    "has_pdf": (directory / "report.pdf").exists(),
                }
            )
        return runs

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "results_root": str(root)}

    @app.get("/api/catalog")
    def catalog() -> dict[str, Any]:
        return {
            "environments": sorted(ENV_REGISTRY),
            "algorithms": list(ALL_ALGORITHMS),
            "metrics": [spec.name for spec in METRIC_SPECS],
        }

    @app.get("/api/runs")
    def runs() -> dict[str, Any]:
        return {"results_root": str(root), "runs": list_runs()}

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        try:
            run_dir = _safe_run_dir(root, run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            raise HTTPException(status_code=404, detail="run not found")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary_path = run_dir / "summary.csv"
        summary = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
        return {"manifest": manifest, "summary_csv": summary}

    @app.get("/api/runs/{run_id}/files/{filename:path}")
    def run_file(run_id: str, filename: str) -> FileResponse:
        try:
            run_dir = _safe_run_dir(root, run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not filename.startswith(_ALLOWED_PREFIXES):
            raise HTTPException(status_code=403, detail="file is not exposed")
        target = (run_dir / filename).resolve()
        if run_dir not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(target)

    @app.post("/api/run-demo")
    def run_demo(request: DemoRequest) -> dict[str, Any]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = request.name or f"demo-{stamp}"
        try:
            run_dir = _safe_run_dir(root, run_id)
            if run_dir.exists() and any(run_dir.iterdir()):
                raise HTTPException(status_code=409, detail="run id already exists")
            config = build_demo_config(seeds=request.seeds)
            result = run_experiment(
                config, run_dir, make_artifacts=True, overwrite=False, max_episodes=2000
            )
        except HTTPException:
            raise
        except Exception as exc:  # pragma: no cover - surfaced as HTTP 500
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "run_id": run_id,
            "n_episodes": int(len(result.episodes)),
            "report_url": f"/api/runs/{run_id}/files/report.html",
            "pdf_url": f"/api/runs/{run_id}/files/report.pdf",
        }

    return app


def main() -> None:  # pragma: no cover - exercised through uvicorn/CLI
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
