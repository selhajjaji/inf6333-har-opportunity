"""Figures et tableau du rapport (étape 7), à partir des résultats déjà sauvegardés.

Rien n'est réentraîné ni recalculé : on relit results/metrics/. Format des figures : largeur
d'une colonne IEEE (8,8 cm ≈ 3,46 po), police de 8 pt partout (texte, graduations, légendes,
annotations), PNG 300 dpi ET PDF (polices TrueType intégrées), dans results/figures/report/.
Couleurs : palette Okabe-Ito (lisible par les personnes daltoniennes), doublée de hachures
pour les barres ; cartes de chaleur séquentielles (Blues) ou divergentes (RdBu).

Tableau : results/metrics/table_report.csv (valeurs brutes) et table_report.md (mis en forme,
virgule décimale). La latence vient de results/metrics/timing.csv (python -m src.timing).

Usage : python -m src.report   (après src.classic, src.deep, src.deep --augment, src.orientation
                                et src.timing)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from src.evaluate import FIG_DIR, FR, METRICS_DIR

OUT = FIG_DIR / "report"
WIDTH = 8.8 / 2.54  # largeur d'une colonne IEEE, en pouces
PAD = 0.03  # marge autour du cadre serré à l'enregistrement (pouces), comprise dans WIDTH
MODELS = ["rf", "svm", "cnn", "cnn_aug"]
LABELS = {"dummy": "Classe majoritaire", "rf": "RF", "svm": "SVM", "cnn": "1D-CNN",
          "cnn_aug": "1D-CNN + inversions"}
CLASSES = ["Stand", "Walk", "Sit", "Lie"]
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7"]
HATCHES = ["", "//", "..", "xx"]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8,
    "figure.titlesize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def fr_num(x: float, nd: int = 2) -> str:
    """Nombre avec virgule décimale (rapport en français)."""
    return f"{x:.{nd}f}".replace(".", ",")


def comma_ticks(ax, axis: str = "y", nd: int | None = None) -> None:
    """Graduations avec virgule décimale (format général si nd est None)."""
    fmt = (lambda v, _: fr_num(v, nd)) if nd is not None else \
        (lambda v, _: f"{v:g}".replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(fmt))


def save(fig, name: str) -> list[Path]:
    """PNG 300 dpi et PDF. Avec bbox_inches="tight", la figure enregistrée peut dépasser la
    largeur demandée (étiquettes, légende) : on rétrécit alors le canevas jusqu'à ce que le
    résultat tienne dans une colonne, pour qu'aucune réduction ne fasse passer la police
    sous 8 pt une fois la figure insérée à la largeur de la colonne."""
    for _ in range(5):
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb.width + 2 * PAD <= WIDTH:
            break
        fig.set_figwidth(fig.get_figwidth() - (bb.width + 2 * PAD - WIDTH) - 0.02)
        if fig.get_layout_engine() is not None:
            fig.get_layout_engine().execute(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"{name}.png", OUT / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight", pad_inches=PAD)
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=PAD)
    plt.close(fig)
    return paths


def summary(model: str, protocol: str) -> dict:
    return json.loads((METRICS_DIR / f"{model}_{protocol}_summary.json").read_text(encoding="utf-8"))


# --- a, b : matrices de confusion 2 × 2 ---
def confusion_grid(protocol: str) -> list[Path]:
    """Matrices cumulées sur les plis, normalisées par ligne : rappel en % (entier), une par modèle.

    Pourcentages entiers plutôt que 0,95 : à 8 pt dans une demi-colonne, deux décimales ne
    tiennent pas dans les cases. Chaque ligne somme à 100 (à l'arrondi près).
    """
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH * 0.98), sharex=True, sharey=True)
    labels = [FR[c] for c in CLASSES]
    for k, (ax, m) in enumerate(zip(axes.flat, MODELS)):
        s = summary(m, protocol)
        cm = np.array(s["confusion_matrix_counts"])
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.vectorize(lambda v: f"{100 * v:.0f}")(norm)
        sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=False,
                    annot_kws={"fontsize": 8}, square=True, linewidths=0.3, linecolor="white",
                    xticklabels=labels, yticklabels=labels)
        ax.set_title(f"{LABELS[m]}\nF1 macro pooled : {fr_num(s['pooled']['f1_macro'])}")
        ax.tick_params(length=0)
        if k % 2 == 0:
            ax.set_ylabel("Classe réelle")
        if k >= 2:
            ax.set_xlabel("Classe prédite")
            ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    return save(fig, f"confusion_grid_{protocol}")


# --- c : F1 macro par pli de (b) ---
def f1_by_subject_b() -> list[Path]:
    subjects = ["S1", "S2", "S3", "S4"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    w = 0.2
    x = np.arange(len(subjects))
    for i, m in enumerate(MODELS):
        f1 = pd.read_csv(METRICS_DIR / f"{m}_b_folds.csv").set_index("fold").loc[subjects, "f1_macro"]
        ax.bar(x + (i - 1.5) * w, f1, w, color=OKABE_ITO[i], hatch=HATCHES[i], edgecolor="black",
               lw=0.5, label=LABELS[m])
    ax.set_xticks(x, [f"Test : {s}" for s in subjects])
    ax.set_ylabel("F1 macro")
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.linspace(0, 1, 6), [fr_num(v, 1) for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              columnspacing=1.0, handlelength=1.6)
    fig.tight_layout()
    return save(fig, "f1_by_subject_b")


# --- d : courbes d'apprentissage du pli S3 de (b) ---
def learning_curves_s3() -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.3), sharex="col", sharey="row")
    for j, m in enumerate(["cnn", "cnn_aug"]):
        h = pd.read_csv(METRICS_DIR / f"{m}_b_history.csv")
        h = h[h["fold"] == "S3"]
        best = int(pd.read_csv(METRICS_DIR / f"{m}_b_folds.csv").set_index("fold").loc["S3", "best_epoch"])
        top, bot = axes[0, j], axes[1, j]
        top.plot(h["epoch"], h["train_loss"], "-", color="#0072B2", lw=1.2, label="Entraînement")
        top.plot(h["epoch"], h["val_loss"], "--", color="#D55E00", lw=1.2, label="Validation")
        bot.plot(h["epoch"], h["val_f1_macro"], "-", color="#009E73", lw=1.2,
                 label="F1 macro (validation)")
        for ax in (top, bot):
            ax.axvline(best, color="black", ls=":", lw=1)
            ax.grid(alpha=0.3)
        top.set_title(f"{LABELS[m]}\narrêt : époque {best}")
        bot.set_xlabel("Époque")
    axes[0, 0].set_ylabel("Perte pondérée")
    axes[1, 0].set_ylabel("F1 macro (val.)")
    comma_ticks(axes[0, 0], nd=1)
    comma_ticks(axes[1, 0], nd=2)
    handles = axes[0, 0].get_lines()[:2] + axes[1, 0].get_lines()[:1]
    fig.tight_layout(h_pad=0.4, w_pad=0.4, rect=(0, 0.11, 1, 1))
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=2,
               frameon=False, handlelength=1.6, columnspacing=1.0)
    return save(fig, "learning_curves_s3_b")


# --- e1 : orientation des capteurs ---
def orientation() -> list[Path]:
    """Direction de la gravité (a_axe / |a|) : lignes = capteur-axe, colonnes = sujets."""
    df = pd.read_csv(METRICS_DIR / "orientation_by_subject.csv")
    sensors = list(dict.fromkeys(df["sensor"]))
    rows = [f"{s} {a}" for s in sensors for a in "XYZ"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.9), sharey=True)
    for ax, posture in zip(axes, ("Stand", "Lie")):
        d = df[(df["posture"] == posture) & df["quantity"].str.startswith("gravity_dir")]
        d = d.assign(row=d["sensor"] + " " + d["quantity"].str[-1])
        mat = d.pivot(index="row", columns="subject", values="value").loc[rows]
        im = sns.heatmap(mat, annot=np.vectorize(lambda v: fr_num(v, 1))(mat.to_numpy()), fmt="",
                         cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar=False,
                         annot_kws={"fontsize": 8}, linewidths=0.2, linecolor="white")
        for i in range(1, len(sensors)):
            ax.axhline(3 * i, color="black", lw=0.8)
        ax.set_title(FR[posture])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(length=0)
        ax.tick_params(axis="x", rotation=0)
    cbar = fig.colorbar(im.collections[0], ax=axes, orientation="horizontal", fraction=0.035,
                        pad=0.04, aspect=35)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_ticklabels([fr_num(v, 1) for v in (-1, -0.5, 0, 0.5, 1)])
    cbar.set_label("Composante de la gravité sur l'axe (a_axe / |a|)")
    return save(fig, "orientation_by_subject")


# --- e2 : répartition des classes ---
def class_distribution() -> list[Path]:
    d = np.load("data/processed/windows_2s_50.npz")
    names = [str(c) for c in d["class_names"]]
    counts = pd.crosstab(d["subject"], np.array(names)[d["y"]])[names]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    w = 0.2
    x = np.arange(len(counts))
    for i, c in enumerate(names):
        bars = ax.bar(x + (i - 1.5) * w, counts[c], w, color=OKABE_ITO[i], hatch=HATCHES[i],
                      edgecolor="black", lw=0.5, label=FR[c])
        ax.bar_label(bars, fontsize=8, rotation=90, padding=1.5)
    ax.set_xticks(x, counts.index)
    ax.set_ylabel("Nombre de fenêtres")
    ax.set_ylim(0, counts.to_numpy().max() * 1.28)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              columnspacing=1.0, handlelength=1.6)
    fig.tight_layout()
    return save(fig, "class_distribution_by_subject")


# --- Tableau du rapport ---
def report_table() -> pd.DataFrame:
    """Modèle × protocole. Latence : mesurée sur le pli S1 de (b) seulement (src.timing), donc
    rapportée sur les lignes (b) ; non mesurée pour (a) ni pour la classe majoritaire."""
    summ = pd.read_csv(METRICS_DIR / "results_summary.csv")
    timing = pd.read_csv(METRICS_DIR / "timing.csv")
    lat = timing[timing["mode"] == "latence"].set_index("model")["total_ms_per_window"]
    rows = []
    for _, r in summ.iterrows():
        rows.append({
            "model": r["model"], "protocol": r["protocol"], "n_folds": r["n_folds"],
            "accuracy_mean": r["accuracy_mean"],
            "f1_macro_mean": r["f1_macro_mean"], "f1_macro_std": r["f1_macro_std"],
            "pooled_f1_macro": r["pooled_f1_macro"],
            "f1_Lie_mean": r["f1_Lie_mean"], "f1_Lie_n_folds": r["f1_Lie_n_folds"],
            "train_time_s_mean": r["train_time_s_mean"],
            "model_size_bytes_mean": r["model_size_bytes_mean"],
            "latency_ms_S1_b_1thread": lat.get(r["model"], np.nan) if r["protocol"] == "b" else np.nan,
        })
    t = pd.DataFrame(rows)
    t.to_csv(METRICS_DIR / "table_report.csv", index=False, float_format="%.6g")

    def size(b):
        return f"{fr_num(b / 1e6, 1)} Mo" if b >= 1e6 else f"{fr_num(b / 1e3, 0)} ko" if b >= 1e3 else f"{b:.0f} o"

    lines = ["| Modèle | Prot. | Exactitude | F1 macro (moy. ± é.-t.) | F1 macro pooled | "
             "F1 « Couché » | Entraînement (s) | Taille | Latence (ms) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lat_s = "—" if np.isnan(r.latency_ms_S1_b_1thread) else fr_num(r.latency_ms_S1_b_1thread, 2)
        lines.append(
            f"| {LABELS[r.model]} | ({r.protocol}) | {fr_num(r.accuracy_mean, 3)} | "
            f"{fr_num(r.f1_macro_mean, 3)} ± {fr_num(r.f1_macro_std, 3)} | "
            f"{fr_num(r.pooled_f1_macro, 3)} | {fr_num(r.f1_Lie_mean, 3)} | "
            f"{fr_num(r.train_time_s_mean, 1)} | {size(r.model_size_bytes_mean)} | {lat_s} |")
    notes = [
        "",
        "Moyennes sur les plis : 24 en (a), 4 en (b). F1 « Couché » : moyenne sur les plis où la",
        "classe est définie (20 plis en (a) : les séances Drill n'ont pas de « Couché »). F1 macro",
        "pooled : calculé sur la matrice de confusion cumulée sur tous les plis. Entraînement :",
        "ajustement final par pli, réglage des hyperparamètres non compté (RF, SVM), sur 8 cœurs",
        "(RF : tous les cœurs ; SVM : 1 fil ; CNN : 4 fils PyTorch). Taille : pickle du modèle.",
        "Latence : une fenêtre brute (2 s, 42 canaux) jusqu'à la classe prédite, caractéristiques",
        "comprises pour RF et SVM, 1 fil, médiane de 5 répétitions sur 300 fenêtres ; mesurée sur",
        "les modèles du pli S1 du protocole (b) seulement (python -m src.timing).",
    ]
    (METRICS_DIR / "table_report.md").write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    return t


def main() -> None:
    produced = []
    produced += confusion_grid("b")
    produced += confusion_grid("a")
    produced += f1_by_subject_b()
    produced += learning_curves_s3()
    produced += orientation()
    produced += class_distribution()
    report_table()
    print("Figures :\n  " + "\n  ".join(str(p) for p in produced))
    print("Tableau : results/metrics/table_report.csv et table_report.md")


if __name__ == "__main__":
    main()
