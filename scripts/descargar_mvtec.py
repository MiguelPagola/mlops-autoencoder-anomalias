"""Coloca una clase de MVTec AD en data/raw/<clase>.

Acepta el fichero tal como lo tengas:
  * el zip del curso (p. ej. mvtec_bottle.zip, descargado del SharePoint),
  * el .tar.xz de una clase descargado de la web oficial de MVTec
    (https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads),
  * o un enlace directo a cualquiera de los dos.

Uso:
    python scripts/descargar_mvtec.py --archivo mvtec_bottle.zip
    python scripts/descargar_mvtec.py --archivo ~/Descargas/bottle.tar.xz
    python scripts/descargar_mvtec.py --url "<enlace directo>"

Licencia: CC BY-NC-SA 4.0 -> uso docente/investigación sí; uso comercial NO.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def _find_category_root(folder: Path) -> Path:
    """Busca la carpeta que contiene train/good (el zip o tar puede traer carpetas intermedias)."""
    for candidate in sorted(folder.rglob("good")):
        if candidate.parent.name == "train" and candidate.is_dir():
            return candidate.parent.parent
    sys.exit("El archivo no tiene la estructura de MVTec AD (no encuentro <clase>/train/good).")


def _summary(root: Path) -> None:
    n_train = len(list((root / "train" / "good").glob("*.png")))
    test_dirs = sorted(p.name for p in (root / "test").iterdir() if p.is_dir())
    print(f"OK: {root}  ({n_train} imágenes de entrenamiento; test: {', '.join(test_dirs)})")


def extract(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest, prefix="_extraer_") as tmp:
        print(f"Extrayendo {archive.name} ...")
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
        found = _find_category_root(Path(tmp))
        target = dest / found.name
        if target.exists():
            sys.exit(f"Ya existe {target}. Bórrala antes si quieres sustituirla.")
        shutil.move(str(found), str(target))
    _summary(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Instala una clase de MVTec AD en data/raw")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--archivo", type=Path, help="zip o tar.xz ya descargado")
    src.add_argument("--url", help="enlace directo al zip o tar.xz")
    parser.add_argument("--destino", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    if args.archivo:
        extract(args.archivo.expanduser(), args.destino)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "descarga"
            print("Descargando ...")
            urllib.request.urlretrieve(args.url, target)
            extract(target, args.destino)
    print("Recuerda: MVTec AD tiene licencia CC BY-NC-SA 4.0 (no comercial).")


if __name__ == "__main__":
    main()
