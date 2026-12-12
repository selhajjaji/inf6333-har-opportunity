"""Protocoles d'évaluation et mesures, communs aux approches classique et profonde.

Deux protocoles, toujours avec un découpage par GROUPES (séance ou sujet), jamais par fenêtre :
des fenêtres qui se chevauchent à 50 % fuiraient sinon de l'entraînement vers le test.
  (a) par sujet : pour chaque sujet, on entraîne sur 5 de ses séances et on teste sur la 6e
      (6 plis par sujet, 24 au total). Groupes internes (réglage) : les séances d'entraînement.
  (b) nouvelle personne : on entraîne sur 3 sujets et on teste sur le 4e (4 plis).
      Groupes internes (réglage) : les sujets d'entraînement.

Un modèle est fourni par une fabrique make_model(fold) -> objet NON entraîné avec fit(X, y) et
predict(X) (interface scikit-learn). fold.inner_groups sert à une validation croisée interne
éventuelle ; ces groupes ne contiennent jamais le groupe de test. À l'étape 5, un réseau PyTorch
enveloppé dans cette interface pourra réutiliser run_protocol tel quel.

Mesures par pli : exactitude, F1 macro, F1 pondéré, F1 par classe, temps d'entraînement (s),
temps d'inférence par fenêtre (ms), taille du modèle (octets, pickle).
Agrégation : moyenne ± écart-type sur les plis, et matrice de confusion cumulée sur tous les plis.
"""

import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

FIG_DIR = Path("results/figures")
METRICS_DIR = Path("results/metrics")

FR = {"Stand": "Debout", "Walk": "Marche", "Sit": "Assis", "Lie": "Couché"}
PROTOCOLS = {"a": "par sujet (une séance laissée de côté)",
             "b": "nouvelle personne (un sujet laissé de côté)"}


@dataclass
class Fold:
    """Un pli : nom, indices d'entraînement et de test, groupes internes de l'entraînement."""
    name: str
    subject: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    inner_groups: np.ndarray  # un groupe par fenêtre d'entraînement


def protocol_splits(protocol: str, subject: np.ndarray, session: np.ndarray) -> Iterator[Fold]:
    """Génère les plis du protocole « a » (séance laissée de côté, par sujet) ou « b » (sujet)."""
    subject = np.asarray(subject)
    session = np.asarray(session)
    if protocol == "a":
        for s in np.unique(subject):
            in_s = subject == s
            for se in np.unique(session[in_s]):
                test = in_s & (session == se)
                train = in_s & (session != se)
                tr = np.flatnonzero(train)
                yield Fold(f"{s}-{se}", s, tr, np.flatnonzero(test), session[tr])
    elif protocol == "b":
        for s in np.unique(subject):
            tr = np.flatnonzero(subject != s)
            yield Fold(s, s, tr, np.flatnonzero(subject == s), subject[tr])
    else:
        raise ValueError(f"Protocole inconnu : {protocol!r} (attendu « a » ou « b »)")


def f1_from_confusion(cm: np.ndarray) -> np.ndarray:
    """F1 par classe à partir d'une matrice de confusion (lignes = vraies classes).

    F1 = 2 VP / (2 VP + FP + FN). NaN si la classe est absente du test ET jamais prédite
    (F1 non défini). Si elle est absente mais prédite à tort, F1 = 0 : l'erreur est comptée.
    """
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    den = 2 * tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, 2 * tp / den, np.nan)


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[dict, np.ndarray]:
    """Exactitude, F1 macro, F1 pondéré et F1 par classe d'un pli. Retourne aussi la matrice.

    F1 macro : moyenne des F1 DÉFINIS (une classe absente et jamais prédite est ignorée, au lieu
    de compter pour 0 ou 1). F1 pondéré : pondéré par le support réel de chaque classe.
    """
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    f1 = f1_from_confusion(cm)
    support = cm.sum(axis=1)
    defined = ~np.isnan(f1)
    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "f1_macro": float(np.nanmean(f1)),
        "f1_weighted": float(np.sum(np.nan_to_num(f1) * support) / support.sum()),
        "f1_per_class": f1,
        "n_classes_defined": int(defined.sum()),
    }, cm


def model_size_bytes(model) -> int:
    """Taille du modèle sérialisé avec pickle (octets)."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def run_protocol(protocol: str, model_name: str, make_model: Callable, X: np.ndarray,
                 y: np.ndarray, subject: np.ndarray, session: np.ndarray,
                 class_names: list[str], on_fold_end: Callable | None = None,
                 verbose: bool = True, metrics_dir: Path = METRICS_DIR,
                 fig_dir: Path = FIG_DIR) -> dict:
    """Entraîne et évalue un modèle sur tous les plis d'un protocole, puis sauvegarde.

    make_model(fold) doit retourner un modèle NON entraîné (fold : objet Fold).
    on_fold_end(fold, model) est appelé après chaque pli (ex. pour récupérer les hyperparamètres
    choisis ou les importances) ; sa valeur de retour (dict ou None) est ajoutée au CSV.
    Fichiers produits : results/metrics/<modèle>_<protocole>_folds.csv, ..._summary.json,
    results/figures/confusion_<modèle>_<protocole>.png (répertoires modifiables avec
    metrics_dir et fig_dir, par exemple pour vérifier une reproduction sans rien écraser).
    """
    n_classes = len(class_names)
    rows, cm_total = [], np.zeros((n_classes, n_classes), dtype=np.int64)
    for fold in protocol_splits(protocol, subject, session):
        model = make_model(fold)
        t0 = time.perf_counter()
        model.fit(X[fold.train_idx], y[fold.train_idx])
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = model.predict(X[fold.test_idx])
        infer_s = time.perf_counter() - t0

        m, cm = fold_metrics(y[fold.test_idx], y_pred, n_classes)
        cm_total += cm
        row = {"fold": fold.name, "subject": fold.subject, "n_train": len(fold.train_idx),
               "n_test": len(fold.test_idx), "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
               "f1_weighted": m["f1_weighted"]}
        row |= {f"f1_{c}": v for c, v in zip(class_names, m["f1_per_class"])}
        row |= {"train_time_s": train_s,
                "infer_ms_per_window": infer_s / len(fold.test_idx) * 1000,
                "model_size_bytes": model_size_bytes(model)}
        if on_fold_end is not None:
            row |= on_fold_end(fold, model) or {}
        rows.append(row)
        if verbose:
            print(f"  [{model_name} | {protocol}] {fold.name:9s} acc {m['accuracy']:.3f}  "
                  f"F1m {m['f1_macro']:.3f}  entr. {train_s:6.1f} s")

    df = pd.DataFrame(rows)
    summary = summarize(df, cm_total, class_names, model_name, protocol)
    save_results(df, summary, cm_total, class_names, model_name, protocol, metrics_dir, fig_dir)
    return summary


def summarize(df: pd.DataFrame, cm_total: np.ndarray, class_names: list[str],
              model_name: str, protocol: str) -> dict:
    """Moyenne ± écart-type sur les plis, et mesures calculées sur la matrice cumulée.

    Les F1 par classe sont moyennés sur les plis où ils sont définis (nanmean) ; le nombre de
    plis utilisés est indiqué. Les mesures « pooled » viennent de la matrice cumulée : elles
    sont toujours définies, même quand « Lie » est absent d'une séance de test (Drill).
    L'écart-type est celui de l'échantillon (ddof=1), calculé sur les plis.
    """
    metric_cols = ["accuracy", "f1_macro", "f1_weighted", *[f"f1_{c}" for c in class_names],
                   "train_time_s", "infer_ms_per_window", "model_size_bytes"]
    per_fold = {c: {"mean": float(df[c].mean()), "std": float(df[c].std(ddof=1)),
                    "n_folds": int(df[c].notna().sum())} for c in metric_cols}
    f1_pooled = f1_from_confusion(cm_total)
    return {
        "model": model_name,
        "protocol": protocol,
        "protocol_desc": PROTOCOLS[protocol],
        "n_folds": len(df),
        "per_fold": per_fold,
        "pooled": {
            "accuracy": float(np.trace(cm_total) / cm_total.sum()),
            "f1_macro": float(np.nanmean(f1_pooled)),
            "f1_per_class": dict(zip(class_names, map(float, f1_pooled))),
        },
        "confusion_matrix_counts": cm_total.tolist(),
        "class_names": list(class_names),
    }


def summary_row(s: dict) -> dict:
    """Une ligne du tableau de synthèse modèle × protocole, à partir d'un résumé de summarize()."""
    pf = s["per_fold"]
    return {
        "model": s["model"], "protocol": s["protocol"], "n_folds": s["n_folds"],
        **{f"{k}_{st}": pf[k][st] for k in ("accuracy", "f1_macro", "f1_weighted", "f1_Lie",
                                            "train_time_s", "infer_ms_per_window",
                                            "model_size_bytes") for st in ("mean", "std")},
        "f1_Lie_n_folds": pf["f1_Lie"]["n_folds"],
        "pooled_accuracy": s["pooled"]["accuracy"], "pooled_f1_macro": s["pooled"]["f1_macro"],
        **{f"pooled_f1_{c}": v for c, v in s["pooled"]["f1_per_class"].items()},
    }


def plot_confusion(cm: np.ndarray, class_names: list[str], title: str, out: Path) -> None:
    """Matrice de confusion normalisée par ligne (rappel), avec les effectifs entre parenthèses."""
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    labels = [FR.get(c, c) for c in class_names]
    annot = np.array([[f"{norm[i, j]:.2f}\n({cm[i, j]})" for j in range(cm.shape[1])]
                      for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, ax=ax,
                xticklabels=labels, yticklabels=labels, cbar_kws={"label": "Part de la ligne"})
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_results(df: pd.DataFrame, summary: dict, cm_total: np.ndarray, class_names: list[str],
                 model_name: str, protocol: str, metrics_dir: Path = METRICS_DIR,
                 fig_dir: Path = FIG_DIR) -> None:
    """Écrit le CSV par pli, le JSON de synthèse et la figure de la matrice de confusion."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}_{protocol}"
    df.to_csv(metrics_dir / f"{stem}_folds.csv", index=False, float_format="%.6g")
    (metrics_dir / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_confusion(cm_total, class_names,
                   f"{model_name} — protocole ({protocol}) {PROTOCOLS[protocol]}\n"
                   f"matrice cumulée sur {len(df)} plis, normalisée par ligne",
                   fig_dir / f"confusion_{stem}.png")
