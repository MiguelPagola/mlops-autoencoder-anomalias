"""Monitorización: ¿los datos de producción se parecen a los de entrenamiento?

Compara la distribución de referencia (imágenes normales reservadas, guardada
DENTRO del modelo al registrarlo) con la ventana actual de predicciones:

  * deriva de ENTRADA: brillo, contraste y nitidez de las imágenes
      test KS (¿es significativo?) + tamaño del efecto (¿es relevante?)
  * deriva de SALIDA:  distribución de puntuaciones (test KS + PSI) y % de alarmas

Significativo no es lo mismo que relevante: con datos reales, dos tandas de fotos
"iguales" ya difieren algo (en MVTec bottle, hasta 1,5 desviaciones típicas). Por eso
la deriva de entrada exige además un desplazamiento de la media >= EFFECT_MIN.

Dos modos:
    python -m aeops.monitor                              # lee logs/predictions.jsonl (lo escribe la API)
    python -m aeops.monitor --simulate brillo=0.6        # sin API: perturba imágenes normales y las puntúa

Perturbaciones disponibles: brillo=<factor>, desenfoque=<radio px>, ruido=<sigma 0-255>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from aeops.config import load_params  # noqa: E402
from aeops.data import load_image  # noqa: E402
from aeops.scoring import input_stats  # noqa: E402

FEATURES = ("score", "brillo", "contraste", "nitidez")
P_VALUE = 0.01      # nivel de significación del test KS
PSI_LIMIT = 0.25    # PSI > 0.25 = cambio importante (regla habitual en la industria)
EFFECT_MIN = 2.0    # desplazamiento mínimo de la media, en desviaciones típicas de la referencia


# --------------------------------------------------------------------------- #
# Perturbaciones (simulan cambios de cámara / iluminación / suciedad en la óptica)
# --------------------------------------------------------------------------- #
def perturb(image: np.ndarray, brillo: float = 1.0, desenfoque: float = 0.0, ruido: float = 0.0,
            rng: np.random.Generator | None = None) -> np.ndarray:
    img = image.astype(np.float32) * brillo
    if desenfoque > 0:
        pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        img = np.asarray(pil.filter(ImageFilter.GaussianBlur(desenfoque)), dtype=np.float32)
    if ruido > 0:
        rng = rng or np.random.default_rng(0)
        img = img + rng.normal(0, ruido, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def parse_perturbation(items: list[str]) -> dict[str, float]:
    allowed = {"brillo", "desenfoque", "ruido"}
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        if key not in allowed:
            raise ValueError(f"Perturbación desconocida: {key} (usa {sorted(allowed)})")
        out[key] = float(value)
    return out


# --------------------------------------------------------------------------- #
# Estadística
# --------------------------------------------------------------------------- #
def psi(reference: np.ndarray, current: np.ndarray, bins: int | None = None) -> float:
    """Population Stability Index con cuantiles de la referencia.

    Con pocas muestras se usan menos intervalos (≈10 muestras por intervalo como mínimo).
    """
    if bins is None:
        bins = int(np.clip(min(len(reference), len(current)) // 10, 2, 10))
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(reference: dict[str, np.ndarray], current: dict[str, np.ndarray], threshold: float) -> dict:
    tests = {}
    for feat in FEATURES:
        ks = ks_2samp(reference[feat], current[feat])
        effect = abs(np.mean(current[feat]) - np.mean(reference[feat])) / (np.std(reference[feat]) + 1e-12)
        significant = ks.pvalue < P_VALUE
        tests[feat] = {
            "ks_stat": round(float(ks.statistic), 4),
            "p_value": float(f"{ks.pvalue:.3g}"),
            "efecto": round(float(effect), 2),
            # puntuaciones: basta con que sea significativo; entrada: además debe ser relevante
            "deriva": bool(significant if feat == "score" else significant and effect >= EFFECT_MIN),
            "media_ref": float(np.mean(reference[feat])),
            "media_actual": float(np.mean(current[feat])),
        }
    score_psi = psi(reference["score"], current["score"])
    tests["score"]["psi"] = round(score_psi, 3)
    tests["score"]["deriva"] = tests["score"]["deriva"] or score_psi > PSI_LIMIT

    input_drift = [f for f in FEATURES[1:] if tests[f]["deriva"]]
    alarm_rate_ref = float(np.mean(reference["score"] > threshold))
    alarm_rate = float(np.mean(current["score"] > threshold))

    if tests["score"]["deriva"] and input_drift:
        diagnosis = (f"DERIVA DE DATOS: cambian las imágenes ({', '.join(input_drift)}) y con ello las puntuaciones. "
                     "Revisar cámara/iluminación; si las piezas son buenas, reentrenar con nuevas imágenes normales.")
    elif tests["score"]["deriva"]:
        diagnosis = ("CAMBIO EN LAS PUNTUACIONES sin cambio aparente en la entrada: "
                     "posible aumento real de defectos en el proceso. Revisar las piezas marcadas.")
    elif input_drift:
        diagnosis = (f"CAMBIO EN LA ENTRADA ({', '.join(input_drift)}) sin efecto aparente en las puntuaciones. "
                     "Cuidado: el modelo puede estar dejando pasar defectos aunque no salten alarmas. "
                     "Revisar la cámara antes de que empeore.")
    else:
        diagnosis = "Sin deriva: los datos actuales se parecen a los de referencia."

    return {
        "n_referencia": int(len(reference["score"])),
        "n_actual": int(len(current["score"])),
        "tasa_alarmas_referencia": round(alarm_rate_ref, 3),
        "tasa_alarmas_actual": round(alarm_rate, 3),
        "tests": tests,
        "deriva": bool(tests["score"]["deriva"] or input_drift),
        "diagnostico": diagnosis,
    }


def plot(reference: dict, current: dict, threshold: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, feat in zip(axes, FEATURES):
        both = np.concatenate([reference[feat], current[feat]])
        bins = np.linspace(both.min(), both.max(), 25)
        ax.hist(reference[feat], bins=bins, alpha=0.6, density=True, label="referencia")
        ax.hist(current[feat], bins=bins, alpha=0.6, density=True, label="actual")
        if feat == "score":
            ax.axvline(threshold, color="k", ls="--", lw=1, label="umbral")
        ax.set_title(feat)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fuentes de datos "actuales"
# --------------------------------------------------------------------------- #
def current_from_logs(log_path: Path, window: int) -> dict[str, np.ndarray]:
    if not log_path.exists():
        sys.exit(f"No existe {log_path}. Arranca la API y envía imágenes (scripts/simular_trafico.py).")
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = records[-window:]
    return {feat: np.array([r[feat] for r in records], dtype=float) for feat in FEATURES}


def current_from_simulation(detector, params: dict, perturbation: dict) -> dict[str, np.ndarray]:
    from aeops.scoring import score_images

    folder = Path(params["data"]["raw_dir"]) / params["data"]["category"] / "test" / "good"
    rng = np.random.default_rng(params["seed"])
    images = [perturb(load_image(p), rng=rng, **perturbation) for p in sorted(folder.glob("*.png"))]
    x = detector._preprocess(np.stack(images)) if len({i.shape for i in images}) == 1 else detector._preprocess(images)
    _, _, scores = score_images(detector.model, x, detector.config["score"])
    stats = input_stats(x)
    return {"score": scores, **{k: np.array(v) for k, v in stats.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Detección de deriva de datos")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--model-uri", default=None, help="por defecto serving_model/ o models:/<modelo>@production")
    parser.add_argument("--log", default=os.environ.get("PREDICTIONS_LOG", "logs/predictions.jsonl"))
    parser.add_argument("--window", type=int, default=30, help="nº de predicciones recientes a analizar")
    parser.add_argument("--simulate", nargs="*", default=None, help="p.ej. brillo=0.6 desenfoque=2")
    parser.add_argument("--out", default="reports/monitoring")
    args = parser.parse_args()

    params = load_params(args.params)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"]))
    uri = args.model_uri or ("serving_model" if Path("serving_model/MLmodel").exists()
                             else f"models:/{params['mlflow']['registered_model']}@production")
    detector = mlflow.pyfunc.load_model(uri).unwrap_python_model()
    ref = detector.reference
    reference = {"score": np.array(ref["scores"]), **{k: np.array(v) for k, v in ref["input_stats"].items()}}

    if args.simulate is not None:
        current = current_from_simulation(detector, params, parse_perturbation(args.simulate))
        origin = f"simulación {args.simulate or '(sin perturbar)'}"
    else:
        current = current_from_logs(Path(args.log), args.window)
        origin = f"últimas {len(current['score'])} predicciones de {args.log}"

    report = drift_report(reference, current, detector.threshold)
    out = Path(args.out)
    plot(reference, current, detector.threshold, out / "deriva.png")
    (out / "deriva.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"Modelo: {uri}   Datos actuales: {origin}")
    print(f"{'variable':<10} {'media ref':>10} {'media act':>10} {'KS':>7} {'p-valor':>9} {'efecto':>7}  deriva")
    for feat, t in report["tests"].items():
        print(f"{feat:<10} {t['media_ref']:>10.4f} {t['media_actual']:>10.4f} {t['ks_stat']:>7.3f} {t['p_value']:>9.2g} "
              f"{t['efecto']:>6.1f}σ  {'SÍ' if t['deriva'] else 'no'}")
    print(f"PSI(score) = {report['tests']['score']['psi']}")
    print(f"Tasa de alarmas: referencia {report['tasa_alarmas_referencia']:.1%}  ->  actual {report['tasa_alarmas_actual']:.1%}")
    print(f"\n>> {report['diagnostico']}")
    print(f"Informe: {out / 'deriva.json'}  Figura: {out / 'deriva.png'}")
    sys.exit(2 if report["deriva"] else 0)


if __name__ == "__main__":
    main()
