"""Variabilité du CNN selon la graine, protocole (b) (étape 8).

Lit les F1 macro par pli de cnn et cnn_aug pour la graine 42 (résultats de référence,
results/metrics/) et pour les graines 0, 1 et 2 (results/seeds/seed_<k>/metrics/, produits par
python -m src.deep [--augment] --seed k --protocols b --out-dir results/seeds/seed_k).
La graine ne change que l'initialisation, l'ordre des lots et les inversions d'axes ; la séance
de validation interne reste tirée avec 42. Tous les entraînements utilisent 4 fils PyTorch,
comme la référence (vérifié dans cnn*_hyperparameters.json).

Sortie : results/metrics/seeds_b.csv, en format long :
  - une ligne par (modèle, pli, graine) : F1 macro ;
  - par (modèle, pli) : moyenne et écart-type (ddof=1) sur les 4 graines (seed = "mean_sd") ;
  - au total : F1 macro moyen sur les 4 plis, pour chaque graine, puis moyenne ± écart-type
    de ce total sur les graines (fold = "all").
RF et SVM sont déterministes (random_state=42 ; RF vérifiée identique en --fast et en timing) :
une seule valeur, rapportée pour comparaison.

Usage : python -m src.seeds
"""

import json
from pathlib import Path

import pandas as pd

from src.evaluate import METRICS_DIR

SEEDS_DIR = Path("results/seeds")
SEEDS = [42, 0, 1, 2]
FOLDS = ["S1", "S2", "S3", "S4"]


def folds_file(model: str, seed: int) -> Path:
    base = METRICS_DIR if seed == 42 else SEEDS_DIR / f"seed_{seed}" / "metrics"
    return base / f"{model}_b_folds.csv"


def check_threads(model: str, seed: int) -> int:
    base = METRICS_DIR if seed == 42 else SEEDS_DIR / f"seed_{seed}" / "metrics"
    hp = json.loads((base / f"{model}_hyperparameters.json").read_text(encoding="utf-8"))
    return hp["threads"]


def main() -> None:
    rows = []
    for model in ("cnn", "cnn_aug"):
        for seed in SEEDS:
            threads = check_threads(model, seed)
            d = pd.read_csv(folds_file(model, seed)).set_index("fold")
            for f in FOLDS:
                rows.append({"model": model, "fold": f, "seed": str(seed), "threads": threads,
                             "f1_macro": d.loc[f, "f1_macro"],
                             "best_epoch": d.loc[f, "best_epoch"]})
    per = pd.DataFrame(rows)

    # Total par graine : moyenne des 4 plis (même définition que f1_macro_mean du résumé)
    tot = (per.groupby(["model", "seed"], sort=False)["f1_macro"].mean().reset_index()
           .assign(fold="all"))
    long = pd.concat([per, tot], ignore_index=True)
    agg = (long.groupby(["model", "fold"], sort=False)["f1_macro"]
           .agg(mean="mean", sd=lambda s: s.std(ddof=1), min="min", max="max").reset_index()
           .assign(seed="mean_sd"))
    det = []
    for model in ("rf", "svm"):
        d = pd.read_csv(METRICS_DIR / f"{model}_b_folds.csv").set_index("fold")
        for f in FOLDS:
            det.append({"model": model, "fold": f, "seed": "deterministic",
                        "f1_macro": d.loc[f, "f1_macro"]})
        det.append({"model": model, "fold": "all", "seed": "deterministic",
                    "f1_macro": d.loc[FOLDS, "f1_macro"].mean()})
    out = pd.concat([long, agg.rename(columns={"mean": "f1_macro"}), pd.DataFrame(det)],
                    ignore_index=True)
    cols = ["model", "fold", "seed", "f1_macro", "sd", "min", "max", "best_epoch", "threads"]
    out = out[cols]
    out.to_csv(METRICS_DIR / "seeds_b.csv", index=False, float_format="%.6g")

    # Affichage : moyenne ± é.-t. par modèle et par pli
    pd.set_option("display.width", 200)
    piv = agg.assign(txt=agg["mean"].map("{:.3f}".format) + " ± " + agg["sd"].map("{:.3f}".format))
    table = piv.pivot(index="model", columns="fold", values="txt")[FOLDS + ["all"]]
    for model in ("rf", "svm"):
        d = pd.DataFrame(det)
        d = d[d["model"] == model].set_index("fold")["f1_macro"]
        table.loc[model] = [f"{d[f]:.3f}" for f in FOLDS + ["all"]]
    print(table.to_string())
    print("\nPar graine (F1 macro moyen sur les 4 plis) :")
    print(tot.pivot(index="model", columns="seed", values="f1_macro").round(3).to_string())


if __name__ == "__main__":
    main()
