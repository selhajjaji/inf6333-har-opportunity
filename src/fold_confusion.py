"""Matrices de confusion par pli du protocole (b), pour rf, svm, cnn et cnn_aug.

run_protocol ne sauvegarde que la matrice cumulée sur les plis (<modèle>_b_summary.json). Ce
script réentraîne les modèles des 4 plis de (b) exactement comme la référence :
  - rf et svm : caractéristiques de features_2s_50.npz, hyperparamètres du pli lus dans
    classic_hyperparameters.json (build de src/classic.py, random_state=42) ;
  - cnn et cnn_aug : make_factory de src/deep.py, graine 42, même nombre de fils PyTorch que
    la référence (lu dans cnn*_hyperparameters.json ; le CNN n'est déterministe qu'à nombre de
    fils fixé, voir src/timing.py).

Contrôles, avant toute écriture : le F1 macro de chaque pli doit être celui de
<modèle>_b_folds.csv, et la somme des matrices des 4 plis doit être égale à la matrice cumulée
de <modèle>_b_summary.json. Si un contrôle échoue, rien n'est écrit.

Sortie : results/metrics/confusion_by_fold_b.csv (une ligne par modèle × pli × vraie classe ;
colonnes pred_<classe> = nombre de fenêtres). Aucun autre fichier n'est modifié.
Usage : python -m src.fold_confusion   (~10 min sur CPU, dont l'essentiel pour les deux CNN)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.classic import build
from src.deep import flip_groups, load, load_channel_names, make_deterministic, make_factory
from src.evaluate import METRICS_DIR, fold_metrics, protocol_splits
from src.utils import set_seed

SEED = 42
MODELS = ["rf", "svm", "cnn", "cnn_aug"]
WINDOWS = Path("data/processed/windows_2s_50.npz")
FEATURES = Path("data/processed/features_2s_50.npz")
OUT = METRICS_DIR / "confusion_by_fold_b.csv"


def main() -> None:
    set_seed(SEED)
    make_deterministic()
    # Même nombre de fils que les entraînements de référence du CNN
    threads = {json.loads((METRICS_DIR / f"{m}_hyperparameters.json").read_text(encoding="utf-8"))
               .get("threads") for m in ("cnn", "cnn_aug")}
    if len(threads) != 1 or None in threads:
        raise SystemExit(f"Nombre de fils de référence introuvable ou incohérent : {threads}")
    torch.set_num_threads(threads.pop())
    print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} fils")

    X, y, subject, session, classes = load(WINDOWS)
    names = load_channel_names(WINDOWS)
    d = np.load(FEATURES)
    F = d["F"]
    if not np.array_equal(d["y"], y):
        raise SystemExit("Les étiquettes de features_2s_50.npz et windows_2s_50.npz diffèrent")
    hp = json.loads((METRICS_DIR / "classic_hyperparameters.json").read_text(encoding="utf-8"))

    rows, ok = [], True
    for name in MODELS:
        ref = pd.read_csv(METRICS_DIR / f"{name}_b_folds.csv").set_index("fold")["f1_macro"]
        cm_ref = np.array(json.loads((METRICS_DIR / f"{name}_b_summary.json")
                                     .read_text(encoding="utf-8"))["confusion_matrix_counts"])
        flip = flip_groups(names) if name == "cnn_aug" else None
        cm_sum = np.zeros_like(cm_ref)
        for fold in protocol_splits("b", subject, session):
            tr, te = fold.train_idx, fold.test_idx
            t0 = time.perf_counter()
            if name in ("rf", "svm"):
                model = build(name, hp[name]["per_fold_b"][fold.name])
                model.fit(F[tr], y[tr])
                pred = model.predict(F[te])
            else:
                model = make_factory(subject, session, len(classes), flip)(fold)
                model.fit(X[tr], y[tr])
                pred = model.predict(X[te])
            m, cm = fold_metrics(y[te], pred, len(classes))
            cm_sum += cm
            same = np.isclose(m["f1_macro"], ref[fold.name], rtol=0, atol=1e-6)
            ok &= bool(same)
            print(f"{name:8s} {fold.name} : F1 macro {m['f1_macro']:.6f} (référence "
                  f"{ref[fold.name]:.6f}) {'OK' if same else 'ÉCART'} "
                  f"[{time.perf_counter() - t0:.0f} s]")
            for i, c in enumerate(classes):
                rows.append({"model": name, "fold": fold.name, "true": c,
                             **{f"pred_{p}": int(cm[i, j]) for j, p in enumerate(classes)}})
        same = np.array_equal(cm_sum, cm_ref)
        ok &= same
        print(f"{name:8s} somme des 4 plis = matrice cumulée de {name}_b_summary.json : {same}")

    if not ok:
        raise SystemExit("Contrôle échoué : rien n'est écrit")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Écrit : {OUT}")


if __name__ == "__main__":
    main()
