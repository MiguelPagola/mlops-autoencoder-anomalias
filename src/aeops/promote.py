"""Promoción automática candidate -> production con quality gate.

Reglas:
  1. el candidato debe superar los mínimos absolutos (params.yaml -> quality_gate);
  2. y no puede ser peor que el modelo que ya está en producción (con una tolerancia).

Si se promociona, el modelo anterior conserva el alias "previous" (rollback inmediato).

    python -m aeops.promote
    python -m aeops.promote --rollback        # vuelve a poner en producción el anterior
"""
from __future__ import annotations

import argparse
import sys

import mlflow
from mlflow.exceptions import MlflowException

from aeops.config import load_params
from aeops.quality import check
from aeops.tracking import setup_mlflow

COMPARE_METRIC = "test_image_auroc"


def _version(client, name: str, alias: str):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def promote(params: dict, tolerance: float = 0.01) -> bool:
    setup_mlflow(params)
    client = mlflow.MlflowClient()
    name = params["mlflow"]["registered_model"]

    candidate = _version(client, name, "candidate")
    if candidate is None:
        print("No hay ninguna versión con alias 'candidate'. Ejecuta antes: python -m aeops.register")
        return False
    cand_metrics = client.get_run(candidate.run_id).data.metrics
    print(f"Candidato: {name} v{candidate.version}  {COMPARE_METRIC}={cand_metrics.get(COMPARE_METRIC, float('nan')):.3f}")

    failures = check(cand_metrics, params["quality_gate"])

    production = _version(client, name, "production")
    if production is not None and production.version != candidate.version:
        prod_value = client.get_run(production.run_id).data.metrics.get(COMPARE_METRIC, 0.0)
        print(f"Producción: {name} v{production.version}  {COMPARE_METRIC}={prod_value:.3f}")
        if cand_metrics.get(COMPARE_METRIC, 0.0) < prod_value - tolerance:
            failures.append(f"{COMPARE_METRIC} peor que producción ({prod_value:.3f})")

    if failures:
        print("NO se promociona:\n  - " + "\n  - ".join(failures))
        return False

    if production is not None and production.version != candidate.version:
        client.set_registered_model_alias(name, "previous", production.version)
    client.set_registered_model_alias(name, "production", candidate.version)
    print(f"PROMOCIONADO: {name} v{candidate.version} -> production")
    return True


def rollback(params: dict) -> bool:
    setup_mlflow(params)
    client = mlflow.MlflowClient()
    name = params["mlflow"]["registered_model"]
    previous = _version(client, name, "previous")
    if previous is None:
        print("No hay versión 'previous' a la que volver.")
        return False
    client.set_registered_model_alias(name, "production", previous.version)
    client.delete_registered_model_alias(name, "previous")
    print(f"ROLLBACK: production -> {name} v{previous.version}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Promociona el candidato a producción si pasa el quality gate")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    params = load_params(args.params)
    ok = rollback(params) if args.rollback else promote(params, args.tolerance)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
