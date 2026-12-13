"""Mesure équitable du temps d'inférence (étape 7), sur le pli S1 du protocole (b).

Les temps d'inférence de run_protocol ne sont pas comparables entre approches : la RF prédit
avec tous les cœurs (n_jobs=-1), PyTorch avec 4 fils, et le temps classique ne compte pas le
calcul des caractéristiques (déjà fait une fois pour toutes dans src/features.py). Ici :
  - UN SEUL fil pour tous : variables OMP/MKL/OpenBLAS fixées à 1 AVANT les imports,
    torch.set_num_threads(1), n_jobs=1 pour la RF ;
  - même point de départ : la fenêtre brute (60, 42), filtrée mais non normalisée, jusqu'à la
    classe prédite. Classique = caractéristiques + prédiction (les deux parts sont aussi
    rapportées séparément) ; CNN = z-score + passe avant (+ argmax) ;
  - latence : 300 fenêtres de test (tirées avec la graine 42), une à la fois ;
  - débit : toutes les fenêtres de test du pli en un seul lot ;
  - 5 répétitions après un appel de préchauffage ; on garde la médiane.

Modèles réentraînés sur le pli S1 de (b) : rf et svm avec les hyperparamètres de ce pli
(classic_hyperparameters.json), cnn et cnn_aug comme dans src/deep.py. Contrôle : le F1 macro
obtenu sur le test est comparé à celui des fichiers <modèle>_b_folds.csv.

Sorties : results/metrics/timing.csv, results/figures/timing.png.
Usage : python -m src.timing [--plot-only]
"""

import os

# Doit précéder l'import de numpy, scikit-learn et torch
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.classic import build  # noqa: E402
from src.deep import (flip_groups, load, load_channel_names, make_deterministic,  # noqa: E402
                      make_factory)
from src.evaluate import FIG_DIR, METRICS_DIR, fold_metrics, protocol_splits  # noqa: E402
from src.features import extract_features  # noqa: E402
from src.utils import set_seed  # noqa: E402

SEED = 42
FOLD = "S1"
N_LATENCY = 300
REPEATS = 5
MODELS = ["rf", "svm", "cnn", "cnn_aug"]
WINDOWS = Path("data/processed/windows_2s_50.npz")
FEATURES = Path("data/processed/features_2s_50.npz")


class ClassicPipeline:
    """Fenêtre brute -> caractéristiques (src.features) -> modèle scikit-learn."""

    def __init__(self, model, channel_names, fs):
        self.model, self.channel_names, self.fs = model, channel_names, fs

    def features(self, X):
        return extract_features(X, self.channel_names, fs=self.fs)[0]

    def predict(self, X):
        return self.model.predict(self.features(X))


def time_latency(pipe, X: np.ndarray, classic: bool) -> dict:
    """Une fenêtre à la fois. Retourne les ms par fenêtre (total, et parts si classique)."""
    t_feat = t_pred = 0.0
    t0 = time.perf_counter()
    for i in range(len(X)):
        xi = X[i:i + 1]
        if classic:
            a = time.perf_counter()
            f = pipe.features(xi)
            b = time.perf_counter()
            pipe.model.predict(f)
            c = time.perf_counter()
            t_feat += b - a
            t_pred += c - b
        else:
            pipe.predict(xi)
    total = time.perf_counter() - t0
    n = len(X)
    out = {"total_ms_per_window": total / n * 1e3}
    if classic:
        out |= {"features_ms_per_window": t_feat / n * 1e3, "predict_ms_per_window": t_pred / n * 1e3}
    return out


def time_batch(pipe, X: np.ndarray, classic: bool) -> dict:
    """Toutes les fenêtres en un seul lot."""
    if classic:
        a = time.perf_counter()
        f = pipe.features(X)
        b = time.perf_counter()
        pipe.model.predict(f)
        c = time.perf_counter()
        return {"total_ms_per_window": (c - a) / len(X) * 1e3,
                "features_ms_per_window": (b - a) / len(X) * 1e3,
                "predict_ms_per_window": (c - b) / len(X) * 1e3}
    a = time.perf_counter()
    pipe.predict(X)
    return {"total_ms_per_window": (time.perf_counter() - a) / len(X) * 1e3}


def measure(pipe, X_lat, X_all, classic: bool) -> list[dict]:
    """Préchauffage, puis REPEATS répétitions de chaque mesure ; médiane par colonne."""
    pipe.predict(X_lat[:1])
    pipe.predict(X_all[:256])
    rows = []
    for mode, fn, X in (("latence", time_latency, X_lat), ("débit", time_batch, X_all)):
        reps = pd.DataFrame([fn(pipe, X, classic) for _ in range(REPEATS)])
        med = reps.median().to_dict()
        rows.append({"mode": mode, "n_windows": len(X), **med,
                     "windows_per_s": 1e3 / med["total_ms_per_window"],
                     "total_ms_min": reps["total_ms_per_window"].min(),
                     "total_ms_max": reps["total_ms_per_window"].max()})
    return rows


def plot_timing(df: pd.DataFrame, out: Path) -> None:
    """Latence et débit, ms par fenêtre (échelle log) ; parts caractéristiques / prédiction.

    Format du rapport : une colonne IEEE (8,8 cm), police de 8 pt, 300 dpi. Étiquettes en
    anglais et point décimal (le rapport est rédigé en anglais).
    """
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42})
    labels = {"rf": "RF", "svm": "SVM", "cnn": "CNN", "cnn_aug": "CNN\n+ flips"}

    def fmt(v):
        return f"{v:.2g}"

    fig, axes = plt.subplots(1, 2, figsize=(8.8 / 2.54, 2.5), sharey=True)
    for ax, mode in zip(axes, ("latence", "débit")):
        d = df[df["mode"] == mode].set_index("model").loc[MODELS]
        x = np.arange(len(d))
        feat = d["features_ms_per_window"].fillna(0).to_numpy()
        rest = d["total_ms_per_window"].to_numpy() - feat
        ax.bar(x, feat, color="#E69F00", edgecolor="black", lw=0.5, hatch="//",
               label="Feature extraction")
        ax.bar(x, rest, bottom=feat, color="#0072B2", edgecolor="black", lw=0.5,
               label="Model (z-score and prediction)")
        for xi, tot in zip(x, d["total_ms_per_window"]):
            ax.text(xi, tot * 1.2, fmt(tot), ha="center", va="bottom", fontsize=8)
        ax.set_yscale("log")
        ax.set_xticks(x, [labels[m] for m in d.index])
        ax.set_title("Latency\n(one window at a time)" if mode == "latence"
                     else f"Throughput\n(batch of {int(d['n_windows'].iloc[0])} windows)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0.1, 300)
    axes[0].yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel("ms per window (1 thread)")
    handles, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.5)
    fig.legend(handles, lab, loc="lower center", ncol=2, frameon=False, handlelength=1.6,
               columnspacing=1.0)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Temps d'inférence équitables (1 fil), pli S1 de (b)")
    p.add_argument("--plot-only", action="store_true",
                   help="redessine timing.png à partir de timing.csv, sans rien mesurer")
    if p.parse_args().plot_only:
        plot_timing(pd.read_csv(METRICS_DIR / "timing.csv"), FIG_DIR / "timing.png")
        return
    set_seed(SEED)
    make_deterministic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"Fils : torch {torch.get_num_threads()}, OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}")

    X, y, subject, session, classes = load(WINDOWS)
    X = np.load(WINDOWS)["X"]  # fenêtres brutes telles que stockées (float32)
    names = load_channel_names(WINDOWS)
    fs = float(np.load(WINDOWS)["fs"])
    F = np.load(FEATURES)["F"]
    hp = json.loads((METRICS_DIR / "classic_hyperparameters.json").read_text(encoding="utf-8"))

    fold = next(f for f in protocol_splits("b", subject, session) if f.name == FOLD)
    tr, te = fold.train_idx, fold.test_idx
    lat_idx = np.sort(np.random.default_rng(SEED).choice(te, N_LATENCY, replace=False))
    print(f"Pli {FOLD} de (b) : {len(tr)} fenêtres d'entraînement, {len(te)} de test, "
          f"{N_LATENCY} pour la latence")

    # Contrôle : les caractéristiques recalculées à la volée = celles de features_2s_50.npz
    F_live = extract_features(X[te], names, fs=fs)[0]
    print(f"Caractéristiques recalculées identiques au fichier : "
          f"{np.allclose(F_live, F[te], rtol=1e-10, atol=1e-12)} "
          f"(écart max {np.nanmax(np.abs(F_live - F[te])):.2e})")

    rows = []
    for name in MODELS:
        t0 = time.perf_counter()
        if name in ("rf", "svm"):
            model = build(name, hp[name]["per_fold_b"][FOLD])
            if name == "rf":
                model.set_params(n_jobs=1)
            model.fit(F[tr], y[tr])
            pipe, classic = ClassicPipeline(model, names, fs), True
        else:
            flip = flip_groups(names) if name == "cnn_aug" else None
            pipe = make_factory(subject, session, len(classes), flip)(fold)
            pipe.fit(X[tr], y[tr])
            classic = False
        train_s = time.perf_counter() - t0
        f1 = fold_metrics(y[te], pipe.predict(X[te]), len(classes))[0]["f1_macro"]
        ref = pd.read_csv(METRICS_DIR / f"{name}_b_folds.csv").set_index("fold").loc[FOLD, "f1_macro"]
        print(f"{name:8s} entraîné en {train_s:6.1f} s (1 fil) ; F1 macro test {f1:.6f} "
              f"(référence {ref:.6f})")
        for r in measure(pipe, X[lat_idx], X[te], classic):
            rows.append({"model": name, **r, "train_time_1thread_s": train_s,
                         "f1_macro_test": f1, "f1_macro_reference": ref})
            print(f"   {r['mode']:8s} {r['total_ms_per_window']:9.4f} ms/fenêtre "
                  f"({r['windows_per_s']:9.0f} fenêtres/s)")

    cols = ["model", "mode", "n_windows", "total_ms_per_window", "features_ms_per_window",
            "predict_ms_per_window", "windows_per_s", "total_ms_min", "total_ms_max",
            "train_time_1thread_s", "f1_macro_test", "f1_macro_reference"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df:
            df[c] = np.nan
    df = df[cols]
    df.to_csv(METRICS_DIR / "timing.csv", index=False, float_format="%.6g")
    plot_timing(df, FIG_DIR / "timing.png")
    pd.set_option("display.width", 250)
    print("\n" + df.round(4).to_string())


if __name__ == "__main__":
    main()
