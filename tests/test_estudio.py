"""Estudio con varias semillas: el test no cambia y los resultados se agregan bien."""
import json

from aeops.config import apply_overrides
from aeops.data import prepare


def test_test_split_fixed_across_seeds(params, tmp_path):
    """Cambiar la semilla cambia train/val_normal, pero NO el test (data.test_seed)."""
    splits = []
    for seed in (1, 2):
        out = tmp_path / f"seed{seed}"
        prepare(apply_overrides(params, {"seed": seed, "data.processed_dir": str(out)}))
        splits.append(json.loads((out / "split.json").read_text()))
    assert splits[0]["test"]["files"] == splits[1]["test"]["files"]
    assert splits[0]["val"]["files"] == splits[1]["val"]["files"]
    assert splits[0]["train"]["files"] != splits[1]["train"]["files"]


def test_study_runs_and_aggregates(params, tmp_path):
    from aeops.estudio import run_study

    res = run_study(params, latents=[8, 16], seeds=[0, 1], experiment="tests", out_dir=tmp_path / "estudio")
    assert len(res["runs"]) == 4
    assert set(res["agregado"]) == {8, 16}
    assert res["elegida"] in (8, 16)
    assert all(a["n"] == 2 for a in res["agregado"].values())
    assert {t["metrica"] for t in res["comparaciones"]} == {"val_image_auroc", "test_image_auroc"}
    assert (tmp_path / "estudio" / "estudio.png").exists()
    # relanzarlo no repite los runs ya terminados
    again = run_study(params, latents=[8, 16], seeds=[0, 1], experiment="tests", out_dir=tmp_path / "estudio")
    assert len(again["runs"]) == 4
