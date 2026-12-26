"""Experiment configuration parsing and robustness sweep expansion."""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..controllers import ALL_ALGORITHMS
from ..robustness.config import ConditionSpec, condition_from_dict


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvironmentSpec":
        if not isinstance(data, dict) or "name" not in data:
            raise ValueError("each environment needs a 'name'")
        return cls(name=str(data["name"]), kwargs={k: v for k, v in data.items() if k != "name"})

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, **self.kwargs}


@dataclass(frozen=True)
class SweepFactor:
    key: str
    values: tuple[Any, ...]
    mode: str = "ofat"


@dataclass
class ExperimentConfig:
    name: str
    seeds: list[int]
    environments: list[EnvironmentSpec]
    policies: list[dict[str, Any]]
    conditions: list[ConditionSpec]
    sweep_factors: list[SweepFactor] = field(default_factory=list)
    sweep_meta: dict[str, tuple[str, Any]] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "seeds": list(self.seeds),
            "environments": [env.to_dict() for env in self.environments],
            "policies": copy.deepcopy(self.policies),
            "conditions": [cond.to_dict() for cond in self.conditions],
            "sweep_factors": [
                {"key": f.key, "values": list(f.values), "mode": f.mode}
                for f in self.sweep_factors
            ],
            "sweep_meta": {
                name: [factor, meta_value]
                for name, (factor, meta_value) in self.sweep_meta.items()
            },
            "output": copy.deepcopy(self.output),
        }


def _parse_seeds(raw: dict[str, Any]) -> list[int]:
    if "seeds" in raw:
        seeds = raw["seeds"]
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("seeds must be a non-empty list of integers")
        parsed = [int(s) for s in seeds]
    else:
        n = int(raw.get("n_seeds", 3))
        base = int(raw.get("seed", 0))
        if n < 1:
            raise ValueError("n_seeds must be positive")
        parsed = [base + i for i in range(n)]
    if any(s < 0 for s in parsed) or len(set(parsed)) != len(parsed):
        raise ValueError("seeds must be unique non-negative integers")
    return parsed


def _parse_policies(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("policies must be a non-empty list")
    policies: list[dict[str, Any]] = []
    for item in raw:
        spec = {"name": item} if isinstance(item, str) else dict(item)
        name = str(spec.get("name", "")).lower()
        if name not in ALL_ALGORITHMS:
            raise ValueError(f"Unknown policy {name!r}; available: {ALL_ALGORITHMS}")
        spec["name"] = name
        if "envs" in spec:
            envs = spec["envs"]
            if not isinstance(envs, list) or not all(isinstance(e, str) for e in envs):
                raise ValueError("policy 'envs' must be a list of environment names")
        policies.append(spec)
    return policies


def _set_dotted(target: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = target
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _expand_sweep(
    sweep: dict[str, Any],
) -> tuple[list[ConditionSpec], list[SweepFactor], dict[str, tuple[str, Any]]]:
    factors_raw = sweep.get("factors") or {}
    if not isinstance(factors_raw, dict) or not factors_raw:
        raise ValueError("sweep.factors must be a non-empty mapping")
    for key, values in factors_raw.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"sweep.factors[{key!r}] must be a non-empty list")
    baseline = copy.deepcopy(sweep.get("baseline") or {})
    if not isinstance(baseline, dict):
        raise ValueError("sweep.baseline must be a mapping")
    baseline.pop("name", None)
    mode = str(sweep.get("mode", "ofat")).lower()
    if mode not in ("ofat", "grid"):
        raise ValueError("sweep.mode must be 'ofat' or 'grid'")

    conditions: list[ConditionSpec] = []
    sweep_factors: list[SweepFactor] = []
    meta: dict[str, tuple[str, Any]] = {}
    if mode == "ofat":
        for key, values in factors_raw.items():
            sweep_factors.append(SweepFactor(key=key, values=tuple(values), mode=mode))
            for value in values:
                data = copy.deepcopy(baseline)
                _set_dotted(data, key, value)
                name = f"{key}={value}"
                if name in meta:
                    raise ValueError(f"Duplicate sweep condition name {name!r}")
                conditions.append(condition_from_dict(data, name=name))
                meta[name] = (key, value)
    else:
        keys = list(factors_raw)
        for key in keys:
            sweep_factors.append(SweepFactor(key=key, values=tuple(factors_raw[key]), mode=mode))
        for combo in itertools.product(*(factors_raw[k] for k in keys)):
            data = copy.deepcopy(baseline)
            parts = []
            for key, value in zip(keys, combo):
                _set_dotted(data, key, value)
                parts.append(f"{key}={value}")
            name = "__".join(parts)
            if name in meta:
                raise ValueError(f"Duplicate sweep condition name {name!r}")
            conditions.append(condition_from_dict(data, name=name))
            meta[name] = ("grid", None)
    return conditions, sweep_factors, meta


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment config must be a YAML mapping")
    name = str(raw.get("name") or source.stem)
    description = str(raw.get("description") or "")
    seeds = _parse_seeds(raw)

    env_items = raw.get("environments")
    if not isinstance(env_items, list) or not env_items:
        raise ValueError("environments must be a non-empty list")
    environments = [EnvironmentSpec.from_dict(item) for item in env_items]
    env_names = [env.name for env in environments]
    if len(set(env_names)) != len(env_names):
        raise ValueError("environment names must be unique")

    policies = _parse_policies(raw.get("policies"))
    for spec in policies:
        allowed_envs = spec.get("envs")
        if allowed_envs is not None:
            missing = set(allowed_envs) - set(env_names)
            if missing:
                raise ValueError(f"policy {spec['name']!r} references unknown environments {sorted(missing)}")
            if not any(env.name in allowed_envs for env in environments):
                raise ValueError(f"policy {spec['name']!r} is not applicable to any configured environment")

    conditions: list[ConditionSpec] = []
    meta: dict[str, tuple[str, Any]] = {}
    explicit = raw.get("conditions") or []
    if not isinstance(explicit, list):
        raise ValueError("conditions must be a list")
    for i, item in enumerate(explicit):
        cond = condition_from_dict(item or {}, name=(item or {}).get("name", f"condition_{i}"))
        if cond.name in meta:
            raise ValueError(f"Duplicate condition name {cond.name!r}")
        conditions.append(cond)
        meta[cond.name] = ("", None)

    sweep_factors: list[SweepFactor] = []
    if raw.get("sweep"):
        sweep_conditions, sweep_factors, sweep_meta = _expand_sweep(raw["sweep"])
        for cond in sweep_conditions:
            if cond.name in meta:
                raise ValueError(f"Duplicate condition name {cond.name!r}")
            conditions.append(cond)
        meta.update(sweep_meta)
    if not conditions:
        conditions = [ConditionSpec(name="nominal")]
        meta["nominal"] = ("", None)

    output = {
        "save_trajectories": True,
        "plots": True,
        "formats": ["pdf", "xlsx", "tex", "html"],
        "title": None,
    }
    output.update(raw.get("output") or {})
    formats = output.get("formats") or []
    allowed_formats = {"pdf", "xlsx", "tex", "html"}
    if not isinstance(formats, list) or not set(formats) <= allowed_formats:
        raise ValueError(f"output.formats must be a subset of {sorted(allowed_formats)}")

    config = ExperimentConfig(
        name=name,
        seeds=seeds,
        environments=environments,
        policies=policies,
        conditions=conditions,
        sweep_factors=sweep_factors,
        sweep_meta=meta,
        output=output,
        description=description,
        source_path=str(source.resolve()),
    )
    if "tolerances" in output:
        from .sensitivity import validate_grid

        validate_grid(config)
    return config


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """Rebuild an ExperimentConfig from a resolved config mapping."""
    environments = [
        EnvironmentSpec(name=str(item["name"]), kwargs={k: v for k, v in item.items() if k != "name"})
        for item in data["environments"]
    ]
    conditions = [condition_from_dict(item) for item in data["conditions"]]
    sweep_factors = [
        SweepFactor(key=str(f["key"]), values=tuple(f["values"]), mode=str(f.get("mode", "ofat")))
        for f in data.get("sweep_factors", [])
    ]
    sweep_meta = {
        str(name): (value[0], value[1]) for name, value in (data.get("sweep_meta") or {}).items()
    }
    return ExperimentConfig(
        name=str(data["name"]),
        seeds=[int(s) for s in data["seeds"]],
        environments=environments,
        policies=copy.deepcopy(data["policies"]),
        conditions=conditions,
        sweep_factors=sweep_factors,
        sweep_meta=sweep_meta,
        output=copy.deepcopy(data.get("output") or {}),
        description=str(data.get("description") or ""),
        source_path=None,
    )
