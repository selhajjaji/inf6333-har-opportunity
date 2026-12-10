"""Téléchargement et décompression du jeu Opportunity (UCI id 226).

Usage : python -m src.download
"""

import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

import certifi
from tqdm import tqdm

URL = "https://archive.ics.uci.edu/static/public/226/opportunity+activity+recognition.zip"
RAW_DIR = Path("data/raw")
ZIP_PATH = RAW_DIR / "opportunity.zip"
EXTRACT_DIR = RAW_DIR / "opportunity"

SUBJECTS = ["S1", "S2", "S3", "S4"]
SESSIONS = ["ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill"]
META_FILES = ["column_names.txt", "label_legend.txt"]


def expected_dat_names() -> list[str]:
    """Noms attendus des 24 fichiers .dat (4 sujets × 6 séances)."""
    return [f"{s}-{sess}.dat" for s in SUBJECTS for sess in SESSIONS]


def find_dataset_dir(root: Path = EXTRACT_DIR) -> Path | None:
    """Retourne le dossier contenant les .dat (structure interne du zip inconnue a priori)."""
    hits = list(root.rglob("S1-ADL1.dat"))
    return hits[0].parent if hits else None


def check_files(data_dir: Path) -> tuple[list[str], list[str]]:
    """Retourne (fichiers .dat manquants, fichiers de métadonnées manquants)."""
    missing_dat = [n for n in expected_dat_names() if not (data_dir / n).is_file()]
    missing_meta = [n for n in META_FILES if not (data_dir / n).is_file()]
    return missing_dat, missing_meta


def download(url: str = URL, dest: Path = ZIP_PATH) -> None:
    """Télécharge le zip avec une barre de progression (fichier temporaire puis renommage)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    # Racines Mozilla (certifi) plutôt que le magasin Windows : sur ce poste, le magasin « CA »
    # contient une ancienne copie expirée d'ISRG Root X2 qui fait échouer la vérification.
    # La vérification du certificat reste entièrement active.
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=ctx) as resp:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="Téléchargement") as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)


def extract(zip_path: Path = ZIP_PATH, dest: Path = EXTRACT_DIR) -> None:
    """Décompresse le zip en refusant tout chemin qui sortirait du dossier de destination."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError(f"Chemin suspect dans l'archive : {member.filename}")
        zf.extractall(dest)


def main() -> int:
    data_dir = find_dataset_dir()
    if data_dir is not None and check_files(data_dir) == ([], []):
        print(f"Données déjà présentes dans {data_dir}, rien à télécharger.")
        return 0

    if not ZIP_PATH.is_file():
        print(f"Téléchargement de {URL}")
        download()
    else:
        print(f"Zip déjà présent : {ZIP_PATH}")

    print(f"Décompression dans {EXTRACT_DIR}")
    extract()

    data_dir = find_dataset_dir()
    if data_dir is None:
        print("ERREUR : aucun fichier S1-ADL1.dat trouvé après décompression.")
        return 1
    missing_dat, missing_meta = check_files(data_dir)
    if missing_dat:
        print(f"ERREUR : fichiers .dat manquants ({len(missing_dat)}) : {missing_dat}")
        return 1
    if missing_meta:
        print(f"ERREUR : fichiers de métadonnées manquants : {missing_meta}")
        return 1
    print(f"OK : 24 fichiers .dat + {', '.join(META_FILES)} présents dans {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
