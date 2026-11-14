"""Etapa train: entrena el autoencoder solo con imágenes normales.

    python -m aeops.train                       # usa params.yaml
    python -m aeops.train --set train.loss=mse  # sobrescribe un parámetro
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import mlflow
import tensorflow as tf

from aeops.config import flatten, load_params
from aeops.data import load_split
from aeops.model import build_autoencoder, make_loss
from aeops.tracking import lineage_tags, setup_mlflow

MODEL_FILE = "autoencoder.keras"


def set_seeds(seed: int) -> None:
    """Reproducibilidad: mismas semillas + operaciones deterministas = mismo modelo."""
    keras.utils.set_random_seed(seed)  # python, numpy y tensorflow
    tf.config.experimental.enable_op_determinism()


def make_dataset(x, batch_size: int, augment: bool, seed: int, shuffle: bool = True) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices(x)
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if augment:
        flip = keras.layers.RandomFlip("horizontal_and_vertical", seed=seed)

        def _augment(batch):
            k = tf.random.uniform([], 0, 4, dtype=tf.int32, seed=seed)
            return tf.image.rot90(flip(batch, training=True), k)

        ds = ds.map(_augment, num_parallel_calls=1, deterministic=True)
    return ds.map(lambda b: (b, b)).prefetch(tf.data.AUTOTUNE)


def train(params: dict, out_dir: str | Path = "models", run_name: str | None = None, nested: bool = False) -> dict:
    set_seeds(params["seed"])
    d, m, t = params["data"], params["model"], params["train"]
    train_x = load_split(d["processed_dir"], "train")["x"]
    val_x = load_split(d["processed_dir"], "val_normal")["x"]

    model = build_autoencoder(d["image_size"], m["base_filters"], m["depth"], m["latent_dim"], m["batch_norm"])
    model.compile(
        optimizer=keras.optimizers.Adam(t["learning_rate"]),
        loss=make_loss(t["loss"], t["ssim_weight"]),
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_name = run_name or f"{d['category']}_{t['loss']}_lat{m['latent_dim']}"
    setup_mlflow(params)
    mlflow.keras.autolog(log_models=False)  # curvas por época, optimizador, resumen del modelo
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tags(lineage_tags(params))
        mlflow.log_params(flatten(params))

        history = model.fit(
            make_dataset(train_x, t["batch_size"], t["augment"], params["seed"]),
            validation_data=make_dataset(val_x, t["batch_size"], False, params["seed"], shuffle=False),
            epochs=t["epochs"],
            shuffle=False,  # el barajado ya lo hace tf.data (make_dataset), con semilla
            callbacks=[keras.callbacks.EarlyStopping(patience=t["patience"], restore_best_weights=True)],
            verbose=2,
        )

        model_path = out_dir / MODEL_FILE
        model.save(model_path)
        mlflow.log_artifact(str(model_path), artifact_path="keras")
        (out_dir / "run_id.txt").write_text(run.info.run_id)

    result = {
        "run_id": run.info.run_id,
        "epochs_trained": len(history.history["loss"]),
        "best_val_loss": float(min(history.history["val_loss"])),
        "model_path": str(model_path),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el autoencoder")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="p.ej. train.loss=mse model.latent_dim=64")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    train(load_params(args.params, args.set), args.out_dir, args.run_name)


if __name__ == "__main__":
    main()
