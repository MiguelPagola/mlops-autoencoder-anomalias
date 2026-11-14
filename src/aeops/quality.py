"""Quality gate: un modelo solo puede ir a producción si supera unos mínimos.

    python -m aeops.quality                      # lee reports/metrics.json y params.yaml
    echo $?                                       # 0 = pasa, 1 = no pasa (la CI se pone en rojo)
"""
from __future__ import annotations

import argparse
import json
import sys

from aeops.config import load_params

# métrica en metrics.json  ->  clave del mínimo en params.yaml (quality_gate)
GATES = {
    "test_image_auroc": "min_image_auroc",
    "test_f1": "min_f1",
}


def check(metrics: dict, gate: dict) -> list[str]:
    """Devuelve la lista de fallos (vacía si el modelo pasa)."""
    failures = []
    for metric, gate_key in GATES.items():
        minimum = gate[gate_key]
        value = metrics.get(metric)
        if value is None:
            failures.append(f"falta la métrica {metric}")
        elif value < minimum:
            failures.append(f"{metric} = {value:.3f} < {minimum:.3f}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Comprueba las métricas contra los mínimos de params.yaml")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--metrics", default="reports/metrics.json")
    args = parser.parse_args()

    gate = load_params(args.params)["quality_gate"]
    with open(args.metrics, encoding="utf-8") as f:
        metrics = json.load(f)

    print("Quality gate")
    for metric, gate_key in GATES.items():
        value = metrics.get(metric, float("nan"))
        ok = "OK " if value >= gate[gate_key] else "NO "
        print(f"  [{ok}] {metric:<18} {value:.3f}  (mínimo {gate[gate_key]:.3f})")
    failures = check(metrics, gate)
    if failures:
        print("RECHAZADO:\n  - " + "\n  - ".join(failures))
        sys.exit(1)
    print("APROBADO")


if __name__ == "__main__":
    main()
