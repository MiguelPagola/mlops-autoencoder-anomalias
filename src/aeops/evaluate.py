"""Etapa evaluate: puntuaciones, umbral, métricas y figuras.

Reglas para no hacer trampa:
  * el umbral se decide con val_normal (percentil) o con val (F1), NUNCA con test;
  * test solo se usa para el informe final.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve  # noqa: E402

from aeops.config import load_params  # noqa: E402
from aeops.data import load_split  # noqa: E402
from aeops.scoring import input_stats, score_images  # noqa: E402
from aeops.tracking import setup_mlflow  # noqa: E402
from aeops.train import MODEL_FILE  # noqa: E402


def choose_threshold(params: dict, normal_scores: np.ndarray, val_scores: np.ndarray, val_labels: np.ndarray) -> float:
    cfg = params["threshold"]
    if cfg["method"] == "percentile":
        return float(np.percentile(normal_scores, cfg["percentile"]))
    if cfg["method"] == "f1_val":
        precision, recall, thresholds = precision_recall_curve(val_labels, val_scores)
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
        return float(thresholds[np.argmax(f1[:-1])])
    raise ValueError(f"Método de umbral desconocido: {cfg['method']}")


def _figures(fig_dir: Path, split: dict, recon, maps, scores, threshold: float) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = split["labels"]
    paths = []

    # 1) Histograma de puntuaciones
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(scores.min(), scores.max(), 30)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.6, label="normales")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.6, label="anómalas")
    ax.axvline(threshold, color="k", ls="--", label=f"umbral = {threshold:.3f}")
    ax.set_xlabel("puntuación de anomalía")
    ax.set_ylabel("nº de imágenes")
    ax.legend()
    ax.set_title("Test: distribución de puntuaciones")
    paths.append(fig_dir / "histograma_puntuaciones.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 2) Curva ROC
    fpr, tpr, _ = roc_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(fpr, tpr, label=f"AUROC = {roc_auc_score(labels, scores):.3f}")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("tasa de falsos positivos")
    ax.set_ylabel("tasa de verdaderos positivos")
    ax.legend(loc="lower right")
    ax.set_title("Test: curva ROC")
    paths.append(fig_dir / "curva_roc.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 3) Ejemplos: entrada | reconstrucción | mapa | máscara real
    normal_idx = np.where(labels == 0)[0][:2]
    anom_idx = np.where(labels == 1)[0][np.argsort(-scores[labels == 1])][:4]
    idx = np.concatenate([normal_idx, anom_idx])
    fig, axes = plt.subplots(len(idx), 4, figsize=(8, 2 * len(idx)))
    vmax = float(np.percentile(maps, 99.5))
    for row, i in enumerate(idx):
        panels = [split["x"][i], recon[i], maps[i], split["masks"][i]]
        titles = ["entrada", "reconstrucción", "mapa de anomalía", "defecto real"]
        for col, (img, title) in enumerate(zip(panels, titles)):
            ax = axes[row, col]
            if col == 2:
                ax.imshow(img, cmap="jet", vmin=0, vmax=vmax)
            elif col == 3:
                ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=9)
        axes[row, 0].set_ylabel(f"{str(split['names'][i]).split('/')[-2]}\ns={scores[i]:.3f}", fontsize=8)
    paths.append(fig_dir / "ejemplos.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=110)
    plt.close(fig)
    return paths


def evaluate(params: dict, model_dir: str | Path = "models", report_dir: str | Path = "reports", run_id: str | None = None) -> dict:
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    d, score_cfg = params["data"], params["score"]
    model = keras.models.load_model(model_dir / MODEL_FILE, compile=False)

    normal = load_split(d["processed_dir"], "val_normal")
    val = load_split(d["processed_dir"], "val")
    test = load_split(d["processed_dir"], "test")

    _, _, normal_scores = score_images(model, normal["x"], score_cfg)
    _, _, val_scores = score_images(model, val["x"], score_cfg)
    test_recon, test_maps, test_scores = score_images(model, test["x"], score_cfg)

    threshold = choose_threshold(params, normal_scores, val_scores, val["labels"])
    test_pred = (test_scores > threshold).astype(int)
    y = test["labels"]

    metrics = {
        "val_image_auroc": roc_auc_score(val["labels"], val_scores),
        "test_image_auroc": roc_auc_score(y, test_scores),
        "test_pixel_auroc": roc_auc_score(test["masks"].ravel(), test_maps.ravel()),
        "test_f1": f1_score(y, test_pred, zero_division=0),
        "test_precision": precision_score(y, test_pred, zero_division=0),
        "test_recall": recall_score(y, test_pred, zero_division=0),
        "test_accuracy": float((test_pred == y).mean()),
        "threshold": threshold,
    }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}

    # Ficheros que viajan con el modelo: umbral + forma de puntuar + referencia para monitorizar
    model_cfg = {
        "image_size": d["image_size"],
        "score": score_cfg,
        "threshold": metrics["threshold"],
        "threshold_method": params["threshold"]["method"],
    }
    (model_dir / "threshold.json").write_text(json.dumps(model_cfg, indent=2))
    reference = {"scores": normal_scores.round(6).tolist(), "input_stats": input_stats(normal["x"])}
    (model_dir / "reference.json").write_text(json.dumps(reference))

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    figures = _figures(report_dir / "figures", test, test_recon, test_maps, test_scores, threshold)

    # Registrar en el MISMO run de MLflow que el entrenamiento
    setup_mlflow(params)
    run_id = run_id or (model_dir / "run_id.txt").read_text().strip()
    with mlflow.start_run(run_id=run_id, nested=mlflow.active_run() is not None):
        mlflow.log_metrics(metrics)
        for fig in figures:
            mlflow.log_artifact(str(fig), artifact_path="figuras")
        mlflow.log_artifact(str(model_dir / "threshold.json"), artifact_path="keras")

    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el autoencoder y fija el umbral")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--report-dir", default="reports")
    args = parser.parse_args()
    evaluate(load_params(args.params, args.set), args.model_dir, args.report_dir)


if __name__ == "__main__":
    main()
