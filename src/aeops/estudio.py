"""Fase de investigación: comparar arquitecturas repitiendo cada una con varias semillas.

Un solo entrenamiento por arquitectura no basta para compararlas: con pocos datos, el
resultado depende mucho de la semilla. Aquí cada arquitectura (tamaño del espacio latente)
se entrena con N semillas. La semilla cambia:
  - la partición train / val_normal (qué imágenes buenas se usan para entrenar),
  - la inicialización de los pesos y el orden de los lotes.
El test (y la validación con defectos) NO cambia: lo fija `data.test_seed`. Además, con la
misma semilla todas las arquitecturas ven exactamente la misma partición, así que se pueden
comparar por parejas.

    python -m aeops.estudio --latent 32 128 512 --seeds 10     # 30 entrenamientos
    python -m aeops.estudio --latent 32 --seeds 2 --epochs 2   # prueba rápida
    python -m aeops.estudio --resumen                          # tabla, figura y comparación

Organización en MLflow (experimento "estudio-latente"):
    latent_32                      run padre: media y desviación de cada métrica
      latent_32_seed_0 ... _9      runs hijos: un entrenamiento + evaluación cada uno
    latent_128, latent_512 ...
    resumen                        tabla, figura y comparación estadística

Si se interrumpe, al relanzarlo salta los runs que ya terminaron.
"""
from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
from mlflow import MlflowClient

from aeops.config import apply_overrides, load_params
from aeops.tracking import setup_mlflow

EXPERIMENT = "estudio-latente"
METRICS = ["val_image_auroc", "test_image_auroc", "test_f1", "test_pixel_auroc", "test_precision", "test_recall"]
SELECTION = "val_image_auroc"  # la arquitectura se elige con validación, nunca con test


# --------------------------------------------------------------------------- MLflow
def _client(params: dict) -> tuple[MlflowClient, str]:
    setup_mlflow(params)
    exp = mlflow.get_experiment_by_name(params["mlflow"]["experiment"])
    return MlflowClient(), exp.experiment_id


def _find(client: MlflowClient, exp_id: str, filt: str):
    return client.search_runs([exp_id], filter_string=filt, max_results=1000)


def _parent_run(client: MlflowClient, exp_id: str, latent: int) -> str:
    """Run padre de una arquitectura (lo reutiliza si ya existe)."""
    found = _find(client, exp_id, f"tags.`estudio.rol` = 'arquitectura' and tags.`estudio.latent` = '{latent}'")
    if found:
        return found[0].info.run_id
    run = client.create_run(exp_id, run_name=f"latent_{latent}",
                            tags={"estudio.rol": "arquitectura", "estudio.latent": str(latent)})
    client.log_param(run.info.run_id, "model.latent_dim", latent)
    client.set_terminated(run.info.run_id)
    return run.info.run_id


def _done(client: MlflowClient, exp_id: str, latent: int, seed: int) -> bool:
    filt = (f"tags.`estudio.rol` = 'semilla' and tags.`estudio.latent` = '{latent}' "
            f"and tags.`estudio.seed` = '{seed}' and attributes.status = 'FINISHED' "
            f"and metrics.{SELECTION} >= 0")
    return bool(_find(client, exp_id, filt))


def _children(client: MlflowClient, exp_id: str) -> list[dict]:
    rows = []
    for r in _find(client, exp_id, "tags.`estudio.rol` = 'semilla' and attributes.status = 'FINISHED'"):
        if SELECTION not in r.data.metrics:
            continue
        rows.append({
            "latent": int(r.data.tags["estudio.latent"]),
            "seed": int(r.data.tags["estudio.seed"]),
            "epochs": int(r.data.metrics.get("epochs_trained", 0)),
            **{m: r.data.metrics.get(m, float("nan")) for m in METRICS},
        })
    return sorted(rows, key=lambda x: (x["latent"], x["seed"]))


# --------------------------------------------------------------------------- entrenar
def run_study(base: dict, latents: list[int], seeds: list[int], experiment: str = EXPERIMENT,
              out_dir: str | Path = "reports/estudio") -> dict:
    from aeops.data import prepare
    from aeops.evaluate import evaluate
    from aeops.train import train

    base = apply_overrides(base, {"mlflow.experiment": experiment})
    client, exp_id = _client(base)
    total, n = len(latents) * len(seeds), 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in seeds:  # la partición depende solo de la semilla: se prepara una vez
            pending = [lat for lat in latents if not _done(client, exp_id, lat, seed)]
            n += len(latents) - len(pending)
            if not pending:
                continue
            processed = tmp / f"datos_seed_{seed}"
            prepare(apply_overrides(base, {"seed": seed, "data.processed_dir": str(processed)}))
            for latent in pending:
                n += 1
                print(f"\n=== [{n}/{total}] latent_dim={latent}  seed={seed} ===")
                params = apply_overrides(base, {
                    "seed": seed, "model.latent_dim": latent, "data.processed_dir": str(processed),
                })
                parent = _parent_run(client, exp_id, latent)
                out = tmp / f"lat{latent}_seed{seed}"
                with mlflow.start_run(run_id=parent):  # el run de train() queda como hijo
                    res = train(params, out_dir=out / "models", run_name=f"latent_{latent}_seed_{seed}", nested=True)
                client.set_tag(res["run_id"], "estudio.rol", "semilla")
                client.set_tag(res["run_id"], "estudio.latent", str(latent))
                client.set_tag(res["run_id"], "estudio.seed", str(seed))
                client.log_metric(res["run_id"], "epochs_trained", res["epochs_trained"])
                evaluate(params, model_dir=out / "models", report_dir=out / "reports", run_id=res["run_id"])
    return summarize(base, out_dir=out_dir, experiment=experiment)


# --------------------------------------------------------------------------- analizar
def _ci95(x: np.ndarray) -> float:
    from scipy import stats

    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def aggregate(rows: list[dict]) -> dict:
    """Media, desviación, IC 95 %, mínimo y máximo de cada métrica por arquitectura."""
    out = {}
    for latent in sorted({r["latent"] for r in rows}):
        sub = [r for r in rows if r["latent"] == latent]
        out[latent] = {"n": len(sub), "epochs_media": float(np.mean([r["epochs"] for r in sub]))}
        for m in METRICS:
            x = np.array([r[m] for r in sub])
            out[latent][m] = {"media": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                              "ic95": _ci95(x), "min": float(x.min()), "max": float(x.max())}
    return out


def paired_tests(rows: list[dict], metric: str) -> list[dict]:
    """Compara cada par de arquitecturas con las MISMAS semillas (test de Wilcoxon pareado)."""
    from scipy import stats

    by = {(r["latent"], r["seed"]): r[metric] for r in rows}
    latents = sorted({r["latent"] for r in rows})
    out = []
    for a, b in itertools.combinations(latents, 2):
        seeds = sorted(s for (lat, s) in by if lat == a and (b, s) in by)
        if len(seeds) < 2:
            continue
        d = np.array([by[(b, s)] - by[(a, s)] for s in seeds])
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        out.append({"a": a, "b": b, "metrica": metric, "n": len(seeds), "dif_media": float(d.mean()),
                    "ic95": _ci95(d), "b_mejor_en": int((d > 0).sum()), "p_wilcoxon": p})
    return out


def single_seed_winners(rows: list[dict], metric: str = SELECTION) -> dict:
    """Si solo hubiéramos entrenado UNA semilla, ¿qué arquitectura habríamos elegido?"""
    wins: dict[int, int] = {}
    for seed in sorted({r["seed"] for r in rows}):
        sub = [r for r in rows if r["seed"] == seed]
        if len(sub) == len({r["latent"] for r in rows}):
            best = max(sub, key=lambda r: r[metric])["latent"]
            wins[best] = wins.get(best, 0) + 1
    return wins


def plot(rows: list[dict], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    latents = sorted({r["latent"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    shown = ["val_image_auroc", "test_image_auroc", "test_f1"]
    fig, axes = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 3.8))
    for ax, m in zip(axes, shown):
        by = {(r["latent"], r["seed"]): r[m] for r in rows}
        for s in seeds:  # una línea gris por semilla: une la misma partición en cada arquitectura
            ys = [by.get((lat, s), np.nan) for lat in latents]
            ax.plot(range(len(latents)), ys, color="0.75", lw=0.8, zorder=1)
        data = [[by[(lat, s)] for s in seeds if (lat, s) in by] for lat in latents]
        ax.boxplot(data, positions=range(len(latents)), widths=0.45, showfliers=False, zorder=2)
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), i), d, s=14, color="tab:blue", zorder=3)
            ax.scatter([i], [np.mean(d)], marker="D", s=40, color="tab:red", zorder=4)
        ax.set_xticks(range(len(latents)), [f"latente {lat}" for lat in latents])
        ax.set_title(m + ("  (criterio de selección)" if m == SELECTION else ""), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{len(seeds)} semillas por arquitectura · rombo rojo = media · líneas grises = misma semilla", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def summarize(base: dict, out_dir: str | Path = "reports/estudio", experiment: str = EXPERIMENT) -> dict:
    base = apply_overrides(base, {"mlflow.experiment": experiment})
    client, exp_id = _client(base)
    rows = _children(client, exp_id)
    if not rows:
        raise SystemExit(f"No hay runs terminados en el experimento '{experiment}'. Lanza antes el estudio.")
    agg = aggregate(rows)
    tests = paired_tests(rows, SELECTION) + paired_tests(rows, "test_image_auroc")
    best = max(agg, key=lambda lat: agg[lat][SELECTION]["media"])
    result = {"elegida": best, "criterio": SELECTION, "agregado": agg, "comparaciones": tests,
              "ganadora_con_una_sola_semilla": single_seed_winners(rows), "runs": rows}

    # Media y desviación en cada run padre (se ven en la tabla de MLflow)
    for latent, a in agg.items():
        pid = _parent_run(client, exp_id, latent)
        for m in METRICS:
            client.log_metric(pid, f"{m}_media", a[m]["media"])
            client.log_metric(pid, f"{m}_std", a[m]["std"])
        client.log_metric(pid, "n_semillas", a["n"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "estudio.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out_dir / "runs.csv", "w", encoding="utf-8") as f:
        f.write(",".join(["latent", "seed", "epochs", *METRICS]) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ["latent", "seed", "epochs", *METRICS]) + "\n")
    fig = plot(rows, out_dir / "estudio.png")

    old = _find(client, exp_id, "tags.`estudio.rol` = 'resumen'")
    for r in old:
        client.delete_run(r.info.run_id)
    with mlflow.start_run(run_name="resumen", tags={"estudio.rol": "resumen"}):
        mlflow.log_param("arquitectura_elegida", f"latent_{best}")
        mlflow.log_param("criterio", SELECTION)
        for p in (out_dir / "estudio.json", out_dir / "runs.csv", fig):
            mlflow.log_artifact(str(p))

    _print(result)
    return result


def _print(res: dict) -> None:
    agg = res["agregado"]
    print(f"\nEstudio: {len(res['runs'])} runs, {len(agg)} arquitecturas\n")
    head = f"{'latente':>8} {'n':>3} {'épocas':>7}  " + "  ".join(f"{m:>22}" for m in METRICS[:3])
    print(head)
    for lat, a in agg.items():
        cells = "  ".join(f"{a[m]['media']:.3f} ± {a[m]['std']:.3f} [{a[m]['min']:.2f}-{a[m]['max']:.2f}]".rjust(22) for m in METRICS[:3])
        print(f"{lat:>8} {a['n']:>3} {a['epochs_media']:>7.1f}  {cells}")
    print("\nComparaciones pareadas (misma semilla), diferencia = b - a:")
    for t in res["comparaciones"]:
        print(f"  {t['metrica']:<17} {t['b']:>4} vs {t['a']:<4} dif={t['dif_media']:+.3f} ± {t['ic95']:.3f} "
              f"(b mejor en {t['b_mejor_en']}/{t['n']})  p={t['p_wilcoxon']:.3f}")
    print(f"\nCon una sola semilla habríamos elegido: "
          + ", ".join(f"latente {k} en {v} casos" for k, v in sorted(res["ganadora_con_una_sola_semilla"].items())))
    print(f"Elegida (mayor {res['criterio']} medio): latente {res['elegida']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Estudio de arquitecturas con varias semillas")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--latent", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--seeds", type=int, default=10, help="número de semillas (0..N-1)")
    parser.add_argument("--epochs", type=int, default=None, help="acorta cada entrenamiento (pruebas)")
    parser.add_argument("--resumen", action="store_true", help="solo analizar los runs ya hechos")
    parser.add_argument("--experiment", default=EXPERIMENT, help="experimento de MLflow")
    args = parser.parse_args()

    base = load_params(args.params)
    if args.epochs:
        base = apply_overrides(base, {"train.epochs": args.epochs})
    if args.resumen:
        summarize(base, experiment=args.experiment)
    else:
        run_study(base, args.latent, list(range(args.seeds)), experiment=args.experiment)


if __name__ == "__main__":
    main()
