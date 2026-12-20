import shutil

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from rl_controlbench import web  # noqa: E402
from rl_controlbench.web import app as web_app  # noqa: E402
from rl_controlbench.web import create_app  # noqa: E402


def test_dashboard_and_read_only_endpoints(tmp_path, tiny_run_dir):
    shutil.copytree(tiny_run_dir, tmp_path / "tiny")
    secret = tmp_path / "tiny" / "secret.txt"
    secret.write_text("do not serve", encoding="utf-8")
    client = TestClient(create_app(tmp_path))

    index = client.get("/")
    assert index.status_code == 200
    assert "RL-ControlBench" in index.text
    assert "https://" not in index.text.replace("https://github.com", "")

    assert client.get("/api/health").json()["status"] == "ok"
    catalog = client.get("/api/catalog").json()
    assert "inverted_pendulum" in catalog["environments"]
    assert "ppo" in catalog["algorithms"]
    assert "rmse" in catalog["metrics"]

    runs = client.get("/api/runs").json()["runs"]
    assert [item["id"] for item in runs] == ["tiny"]
    assert runs[0]["has_report"] is True

    detail = client.get("/api/runs/tiny")
    assert detail.status_code == 200
    assert detail.json()["manifest"]["experiment"] == "tiny-test"

    for filename, prefix in (
        ("report.pdf", b"%PDF"),
        ("report.xlsx", b"PK"),
        ("report.html", b"<!doctype html"),
        ("plots/comparison_nominal.png", b"\x89PNG"),
    ):
        response = client.get(f"/api/runs/tiny/files/{filename}")
        assert response.status_code == 200
        assert response.content.startswith(prefix)

    assert client.get("/api/runs/tiny/files/secret.txt").status_code == 403
    assert client.get("/api/runs/..%2Fetc/files/report.pdf").status_code in (400, 404)
    assert client.get("/api/runs/missing/files/report.pdf").status_code == 404


def test_post_demo_uses_preset_builder(tmp_path, monkeypatch, tiny_config, tiny_run_dir):
    monkeypatch.setattr(web_app, "build_demo_config", lambda seeds=3, include_sb3=False: tiny_config)
    client = TestClient(create_app(tmp_path))
    response = client.post("/api/run-demo", json={"seeds": 1, "name": "posted-run"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == "posted-run"
    assert payload["n_episodes"] == 8
    assert (tmp_path / "posted-run" / "report.pdf").read_bytes()[:4] == b"%PDF"
    assert client.get("/api/runs/posted-run/files/report.html").status_code == 200
