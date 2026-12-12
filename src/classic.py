"""Approche classique (étape 3) : caractéristiques manuelles + base de référence, RF et SVM.

Modèles (random_state=42 partout) :
  - dummy : DummyClassifier, classe majoritaire de l'entraînement (plancher de comparaison) ;
  - rf    : RandomForestClassifier(class_weight="balanced", n_jobs=-1) ;
  - svm   : Pipeline(StandardScaler, SVC à noyau RBF, class_weight="balanced"). Le StandardScaler
            fait partie du pipeline : la normalisation est apprise sur l'entraînement seulement,
            y compris à l'intérieur de chaque pli de validation interne.

Réglage des hyperparamètres : GridSearchCV avec GroupKFold (jamais un découpage par fenêtre),
scoring="f1_macro".

Choix (justifié par une mesure, pas par une règle générale) : on règle les hyperparamètres
dans le protocole (b) seulement, puis on réutilise dans le protocole (a) les valeurs les plus
souvent choisies sur les 4 plis de (b). Durées mesurées sur cette machine (8 cœurs) : un SVM
prend environ 9 s sur un pli interne de (b) (9 k fenêtres), une RF de 300 arbres environ 14 s.
Estimation avant exécution : environ 20 min pour les grilles dans (b). Mesuré ensuite :
15 min (RF) + 42 min (SVM), car les ajustements parallèles du SVM sont plus lents qu'un
ajustement isolé (voir results/metrics/tuning_*_b.csv). Les régler aussi dans (a)
(24 plis externes × 5 plis internes sur les séances) multiplierait le nombre d'ajustements
par 5 : plus d'une heure pour la RF seule.
Limite à garder en tête : dans (b), les validations internes couvrent à elles toutes les
4 sujets, donc les séances de test de (a) ont un peu influencé le choix des hyperparamètres
(fuite légère, limitée à quelques valeurs discrètes d'une petite grille). Les plis de (b),
eux, sont propres : chaque réglage n'utilise que les 3 sujets d'entraînement du pli.

Mode rapide (--fast) : saute le réglage et réutilise les hyperparamètres déjà choisis, lus dans
results/metrics/classic_hyperparameters.json (aucun fichier de réglage n'est réécrit). Les
ajustements finaux sont les mêmes (random_state=42) : seuls les temps doivent changer.
--out-dir écrit ailleurs que dans results/ (pour vérifier une reproduction sans écraser les
résultats de référence).

Usage : python -m src.classic [--features data/processed/features_2s_50.npz] [--fast]
                              [--out-dir results]
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluate import FIG_DIR, METRICS_DIR, protocol_splits, run_protocol, summary_row
from src.utils import set_seed

SEED = 42

# Petites grilles (taille fixée par la mesure de durée, voir l'en-tête).
# SVM : avec 763 caractéristiques normalisées, gamma="scale" vaut environ 1/763 ≈ 1,3e-3 ;
# la grille couvre un ordre de grandeur de part et d'autre.
GRIDS = {
    "rf": {"n_estimators": [100, 300], "max_depth": [None, 20], "min_samples_leaf": [1, 5]},
    "svm": {"svc__C": [1, 10, 100], "svc__gamma": [1e-4, 1e-3, 1e-2]},
}


def build(model: str, params: dict | None = None):
    """Construit un modèle non entraîné, avec des hyperparamètres éventuels."""
    if model == "dummy":
        est = DummyClassifier(strategy="most_frequent", random_state=SEED)
    elif model == "rf":
        est = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=SEED)
    elif model == "svm":
        est = Pipeline([("scaler", StandardScaler()),
                        ("svc", SVC(kernel="rbf", class_weight="balanced", random_state=SEED))])
    else:
        raise ValueError(model)
    return est.set_params(**(params or {}))


def tune_protocol_b(model: str, F, y, subject, session,
                    metrics_dir: Path = METRICS_DIR) -> pd.DataFrame:
    """Recherche sur grille dans chaque pli de (b), validation interne GroupKFold sur les sujets.

    Avec 3 sujets d'entraînement et 3 plis internes, chaque pli interne laisse un sujet de côté :
    on règle donc pour la généralisation à une nouvelle personne, comme le test externe.
    RF : n_jobs=-1 dans la forêt, recherche séquentielle ; SVM : recherche parallèle (n_jobs=-1).
    """
    rows = []
    for fold in protocol_splits("b", subject, session):
        search = GridSearchCV(build(model), GRIDS[model], scoring="f1_macro",
                              cv=GroupKFold(n_splits=len(np.unique(fold.inner_groups))),
                              n_jobs=1 if model == "rf" else -1, refit=False)
        t0 = time.perf_counter()
        search.fit(F[fold.train_idx], y[fold.train_idx], groups=fold.inner_groups)
        dt = time.perf_counter() - t0
        rows.append({"fold": fold.name, "best_params": json.dumps(search.best_params_),
                     "inner_f1_macro": search.best_score_, "tuning_time_s": dt})
        print(f"  [réglage {model}] test {fold.name} : {search.best_params_} "
              f"(F1 macro interne {search.best_score_:.3f}, {dt:.0f} s)")
    df = pd.DataFrame(rows)
    df.to_csv(metrics_dir / f"tuning_{model}_b.csv", index=False, float_format="%.6g")
    return df


def most_frequent_params(tuning: pd.DataFrame) -> dict:
    """Valeurs les plus souvent choisies sur les plis de (b).

    Égalité : on prend la combinaison de meilleur F1 macro interne moyen.
    """
    counts = Counter(tuning["best_params"])
    top = max(counts.values())
    tied = [p for p, c in counts.items() if c == top]
    best = max(tied, key=lambda p: tuning.loc[tuning["best_params"] == p, "inner_f1_macro"].mean())
    return json.loads(best)


def plot_rf_importances(importances: np.ndarray, names: list[str], out_png: Path,
                        out_csv: Path, top: int = 20) -> pd.DataFrame:
    """Barres horizontales des `top` caractéristiques les plus importantes (moyenne ± é.-t.).

    importances : (n_plis, d), importances par impureté (MDI) des forêts des plis de (b).
    Sauvegarde aussi l'importance cumulée par capteur (somme sur ses caractéristiques).
    """
    mean, std = importances.mean(axis=0), importances.std(axis=0)
    df = pd.DataFrame({"feature": names, "importance_mean": mean, "importance_std": std})
    df["sensor"] = df["feature"].str.split(" ").str[0]
    df = df.sort_values("importance_mean", ascending=False)
    df.to_csv(out_csv, index=False, float_format="%.6g")

    head = df.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(head["feature"], head["importance_mean"], xerr=head["importance_std"],
            color="#4C72B0", edgecolor="black", capsize=2)
    ax.set_xlabel("Importance (diminution moyenne de l'impureté de Gini)")
    ax.set_title(f"Random forest : {top} caractéristiques les plus importantes\n"
                 f"(moyenne ± écart-type sur les {len(importances)} plis du protocole (b))",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Approche classique : dummy, RF et SVM, protocoles a et b")
    p.add_argument("--features", type=Path, default=Path("data/processed/features_2s_50.npz"))
    p.add_argument("--fast", action="store_true",
                   help="sans réglage : réutilise results/metrics/classic_hyperparameters.json")
    p.add_argument("--out-dir", type=Path, default=METRICS_DIR.parent,
                   help="répertoire de sortie (sous-dossiers metrics/ et figures/)")
    a = p.parse_args()
    set_seed(SEED)
    metrics_dir, fig_dir = a.out_dir / "metrics", a.out_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(a.features)
    F, y, subject, session = d["F"], d["y"], d["subject"], d["session"]
    names, classes = list(d["feature_names"]), list(d["class_names"])
    print(f"{F.shape[0]} fenêtres, {F.shape[1]} caractéristiques, classes {classes}")

    t_start = time.perf_counter()
    if a.fast:
        hp_file = METRICS_DIR / "classic_hyperparameters.json"
        chosen = json.loads(hp_file.read_text(encoding="utf-8"))
        print(f"Mode rapide : hyperparamètres lus dans {hp_file}, pas de réglage")
    else:
        chosen = {"dummy": {}}
        for model in ("rf", "svm"):
            print(f"\nRéglage des hyperparamètres : {model}")
            tuning = tune_protocol_b(model, F, y, subject, session, metrics_dir)
            chosen[model] = {"per_fold_b": {r.fold: json.loads(r.best_params)
                                            for r in tuning.itertuples()},
                             "protocol_a": most_frequent_params(tuning)}
        (metrics_dir / "classic_hyperparameters.json").write_text(
            json.dumps(chosen, indent=2, ensure_ascii=False), encoding="utf-8")

    summaries = []
    importances = []

    def keep_importances(fold, model):
        importances.append(model.feature_importances_)

    for model in ("dummy", "rf", "svm"):
        for protocol in ("a", "b"):
            print(f"\nÉvaluation : {model}, protocole ({protocol})")
            if model == "dummy":
                make = lambda fold: build("dummy")
            elif protocol == "b":
                # Chaque pli de (b) utilise SES hyperparamètres, réglés sans son sujet de test
                make = lambda fold, m=model: build(m, chosen[m]["per_fold_b"][fold.name])
            else:
                make = lambda fold, m=model: build(m, chosen[m]["protocol_a"])
            hook = keep_importances if (model, protocol) == ("rf", "b") else None
            summaries.append(run_protocol(protocol, model, make, F, y, subject, session, classes,
                                          on_fold_end=hook, metrics_dir=metrics_dir,
                                          fig_dir=fig_dir))

    imp = plot_rf_importances(np.array(importances), names,
                              fig_dir / "rf_top20_importances.png",
                              metrics_dir / "rf_importances_b.csv")
    by_sensor = imp.groupby("sensor")["importance_mean"].sum().sort_values(ascending=False)
    by_sensor.to_csv(metrics_dir / "rf_importances_by_sensor_b.csv", float_format="%.6g")

    # Tableau de synthèse modèle × protocole
    table = pd.DataFrame([summary_row(s) for s in summaries])
    table.to_csv(metrics_dir / "classic_summary.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print("\n" + table[["model", "protocol", "accuracy_mean", "accuracy_std", "f1_macro_mean",
                        "f1_macro_std", "f1_Lie_mean", "pooled_f1_Lie", "train_time_s_mean",
                        "infer_ms_per_window_mean", "model_size_bytes_mean"]].round(4).to_string())
    print("\nImportance RF cumulée par capteur :\n" + by_sensor.round(3).to_string())
    print(f"\nDurée totale : {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
