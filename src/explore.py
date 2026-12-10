"""Exploration des données Opportunity : figures et résumé des fenêtres.

Prérequis : python -m src.download, puis python -m src.data (pour le .npz).
Usage : python -m src.explore [--npz data/processed/windows_2s_50.npz]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import data as D

FIG_DIR = Path("results/figures")
METRICS_DIR = Path("results/metrics")

# Libellés français pour les figures (les noms du .npz restent ceux de label_legend.txt)
FR = {"Stand": "Debout", "Walk": "Marche", "Sit": "Assis", "Lie": "Couché"}


def plot_class_distribution(npz: dict, out: Path) -> pd.DataFrame:
    """Diagramme à barres groupées : nombre de fenêtres par classe et par sujet."""
    names = npz["class_names"]
    counts = pd.crosstab(pd.Series(npz["subject"], name="Sujet"),
                         pd.Series(names[npz["y"]], name="Classe"))[list(names)]
    ax = counts.rename(columns=FR).plot.bar(
        figsize=(10, 5), color=sns.color_palette("colorblind", len(names)), edgecolor="black", rot=0)
    for container in ax.containers:
        ax.bar_label(container, fontsize=7, padding=1)
    ax.set_ylabel("Nombre de fenêtres")
    ax.set_title("Répartition des classes par sujet (fenêtres retenues)")
    ax.legend(title="Classe")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return counts


def plot_missing_heatmap(missing: pd.DataFrame, out: Path) -> None:
    """Carte de chaleur : % de NaN par canal (lignes) et par sujet (colonnes), données brutes."""
    fig, ax = plt.subplots(figsize=(7.5, 11))
    sns.heatmap(missing[D.SUBJECTS], annot=True, fmt=".2f", cmap="viridis", ax=ax,
                cbar_kws={"label": "% de valeurs manquantes"}, annot_kws={"fontsize": 7})
    ax.set_xlabel("Sujet")
    ax.set_ylabel("Canal")
    ax.set_title("Valeurs manquantes par canal et par sujet\n(données brutes, 6 séances par sujet)")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()


def find_segment(labels: np.ndarray, signals: np.ndarray, code: int, length: int) -> int | None:
    """Premier indice d'un segment de `length` échantillons, tous de la classe `code`, sans NaN."""
    ok = (labels == code) & ~np.isnan(signals).any(axis=1)
    run = 0
    for i, v in enumerate(ok):
        run = run + 1 if v else 0
        if run == length:
            return i - length + 1
    return None


def plot_back_examples(columns: list[str], channels: list[str], legend: dict[int, str],
                       out: Path, duration_s: float = 6.0, cutoff: float = 10.0) -> None:
    """Accélération du dos (3 axes) sur quelques secondes pour chacune des 4 classes (sujet S1).

    Le signal brut est en trait clair et le signal filtré (passe-bas, comme dans src.data)
    en trait foncé.
    """
    fs = 30.0
    length = int(duration_s * fs)
    back = [c for c in channels if c.startswith("InertialMeasurementUnit BACK acc")]
    sessions = {sess: D.load_session("S1", sess, columns, back) for sess in D.SESSIONS}

    fig, axes = plt.subplots(len(legend), 1, figsize=(9, 2.3 * len(legend)), sharex=True)
    colors = sns.color_palette("colorblind", 3)
    t = np.arange(length) / fs
    for ax, (code, name) in zip(axes, legend.items()):
        found = None
        for sess, df in sessions.items():
            raw = df[back].to_numpy()
            start = find_segment(df[D.LABEL_TRACK].to_numpy(), raw, code, length)
            if start is not None:
                found = (sess, raw[start:start + length])
                break
        if found is None:
            ax.text(0.5, 0.5, f"Aucun segment de {duration_s:g} s trouvé", ha="center",
                    transform=ax.transAxes)
            continue
        sess, seg = found
        for j, axis in enumerate("XYZ"):
            filt = D.filter_signal(seg[:, j], fs, cutoff)
            ax.plot(t, seg[:, j], color=colors[j], alpha=0.35, lw=1)
            ax.plot(t, filt, color=colors[j], lw=1.6, label=f"acc{axis}")
        ax.set_title(f"{FR.get(name, name)} ({name}) : S1-{sess}", fontsize=10)
        ax.set_ylabel("mg")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[-1].set_xlabel("Temps (s)")
    fig.suptitle("Accélération du dos (BACK) par classe : brut (clair) et filtré à 10 Hz (foncé)")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Figures d'exploration Opportunity")
    p.add_argument("--npz", type=Path, default=Path("data/processed/windows_2s_50.npz"))
    a = p.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Répartition des classes et résumé (à partir des fenêtres retenues)
    npz = dict(np.load(a.npz))
    counts = plot_class_distribution(npz, FIG_DIR / "class_distribution_by_subject.png")
    summary = counts.copy()
    summary["Total"] = summary.sum(axis=1)
    summary.loc["Total"] = summary.sum()
    summary.to_csv(METRICS_DIR / "data_summary.csv", index_label="subject")
    print(f"Fenêtres par classe et par sujet ({a.npz.name}) :\n{summary.to_string()}")

    # Valeurs manquantes (données brutes, 42 canaux candidats)
    columns = D.read_column_names()
    channels = D.select_channels(columns)
    raw = D.load_all(columns, channels)
    missing = D.missing_by_channel_subject(raw, channels)
    plot_missing_heatmap(missing, FIG_DIR / "missing_by_channel_subject.png")

    # Exemples de signaux
    plot_back_examples(columns, channels, D.read_label_legend(), FIG_DIR / "back_acc_examples.png")
    print(f"Figures écrites dans {FIG_DIR}/ ; résumé dans {METRICS_DIR / 'data_summary.csv'}")


if __name__ == "__main__":
    main()
