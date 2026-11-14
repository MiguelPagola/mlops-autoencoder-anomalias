"""Barrido de hiperparámetros: cada combinación es un run hijo en MLflow.

    python -m aeops.sweep                                   # rejilla por defecto
    python -m aeops.sweep --grid train.loss=mse,ssim,mse_ssim model.latent_dim=32,128 --epochs 20

Después, en la interfaz de MLflow: seleccionar los runs hijos -> "Compare".
"""
from __future__ import annotations

import argparse
import itertools
import tempfile

import mlflow
import yaml

from aeops.config import apply_overrides, load_params
from aeops.evaluate import evaluate
from aeops.tracking import setup_mlflow
from aeops.train import train

DEFAULT_GRID = ["train.loss=mse,mse_ssim", "model.latent_dim=32,128"]


def parse_grid(grid: list[str]) -> dict[str, list]:
    out = {}
    for item in grid:
        key, values = item.split("=", 1)
        out[key] = [yaml.safe_load(v) for v in values.split(",")]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Barrido de hiperparámetros con MLflow")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--grid", nargs="*", default=DEFAULT_GRID)
    parser.add_argument("--epochs", type=int, default=None, help="acorta el entrenamiento de cada run")
    args = parser.parse_args()

    base = load_params(args.params)
    if args.epochs:
        base = apply_overrides(base, {"train.epochs": args.epochs})
    grid = parse_grid(args.grid)
    combos = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    print(f"{len(combos)} combinaciones: {combos}")

    setup_mlflow(base)
    results = []
    with mlflow.start_run(run_name="barrido") as parent:
        mlflow.log_dict({"grid": grid}, "grid.json")
        for combo in combos:
            params = apply_overrides(base, combo)
            name = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in combo.items())
            # cada combinación escribe en una carpeta temporal: no pisa models/ ni reports/
            with tempfile.TemporaryDirectory() as tmp:
                res = train(params, out_dir=f"{tmp}/models", run_name=name, nested=True)
                metrics = evaluate(params, model_dir=f"{tmp}/models", report_dir=f"{tmp}/reports", run_id=res["run_id"])
            results.append((name, metrics["val_image_auroc"], metrics["test_image_auroc"]))
        best = max(results, key=lambda r: r[1])
        mlflow.log_metric("best_val_image_auroc", best[1])
        mlflow.set_tag("mejor_combinacion", best[0])

    print("\nResultados (se elige por AUROC de VALIDACIÓN, no de test):")
    for name, val_auc, test_auc in sorted(results, key=lambda r: -r[1]):
        print(f"  {name:<35} val={val_auc:.3f}  test={test_auc:.3f}")
    print(f"\nRun padre: {parent.info.run_id}")


if __name__ == "__main__":
    main()
