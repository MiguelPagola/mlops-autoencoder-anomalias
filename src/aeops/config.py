"""Carga de la configuración (params.yaml) con posibilidad de sobrescribir valores.

Ejemplo:
    params = load_params(overrides=["train.loss=mse", "model.latent_dim=64"])
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

DEFAULT_PARAMS = Path("params.yaml")


def _parse_value(text: str) -> Any:
    """Convierte '64' -> 64, 'true' -> True, '0.5' -> 0.5, 'mse' -> 'mse'."""
    return yaml.safe_load(text)


def set_by_path(params: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = params
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"Clave desconocida en params: {dotted_key}")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Clave desconocida en params: {dotted_key}")
    node[keys[-1]] = value


def apply_overrides(params: dict, overrides: Iterable[str] | dict | None) -> dict:
    params = copy.deepcopy(params)
    if not overrides:
        return params
    items = overrides.items() if isinstance(overrides, dict) else (
        o.split("=", 1) for o in overrides
    )
    for key, value in items:
        set_by_path(params, key, _parse_value(value) if isinstance(value, str) else value)
    return params


def load_params(path: str | Path = DEFAULT_PARAMS, overrides=None) -> dict:
    with open(path, encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return apply_overrides(params, overrides)


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    """{'train': {'loss': 'mse'}} -> {'train.loss': 'mse'} (útil para MLflow)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, prefix=f"{key}."))
        else:
            out[key] = v
    return out
