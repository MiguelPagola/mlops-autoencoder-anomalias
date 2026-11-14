"""Coloca una clase de MVTec AD en data/raw/<clase>.

MVTec AD se descarga desde la web oficial (hay que aceptar la licencia):
    https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads
Allí hay un enlace por clase (p.ej. bottle.tar.xz, unos cientos de MB).

Uso:
    python scripts/descargar_mvtec.py --archivo ~/Descargas/bottle.tar.xz
    python scripts/descargar_mvtec.py --url <enlace directo a bottle.tar.xz>

Licencia: CC BY-NC-SA 4.0 -> uso docente/investigación sí; uso comercial NO.
"""
from __future__ import annotations

import argparse
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def _check(root: Path) -> None:
    n_train = len(list((root / "train" / "good").glob("*.png")))
    test_dirs = sorted(p.name for p in (root / "test").iterdir() if p.is_dir())
    print(f"OK: {root}  ({n_train} imágenes de entrenamiento; test: {', '.join(test_dirs)})")


def extract(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        category = members[0].name.split("/")[0]
        print(f"Extrayendo '{category}' en {dest}/ ...")
        tar.extractall(dest, filter="data")
    root = dest / category
    _check(root)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Instala una clase de MVTec AD en data/raw")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--archivo", type=Path, help="fichero <clase>.tar.xz ya descargado")
    src.add_argument("--url", help="enlace directo a <clase>.tar.xz")
    parser.add_argument("--destino", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    if args.archivo:
        extract(args.archivo.expanduser(), args.destino)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "categoria.tar.xz"
            print(f"Descargando {args.url} ...")
            urllib.request.urlretrieve(args.url, target)
            extract(target, args.destino)
    print("Recuerda: MVTec AD tiene licencia CC BY-NC-SA 4.0 (no comercial).")


if __name__ == "__main__":
    main()
