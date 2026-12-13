"""Figures et tableaux du rapport (étapes 7 et 8), à partir des résultats déjà sauvegardés.

Rien n'est réentraîné ni recalculé : on relit results/metrics/. Le rapport est rédigé en
anglais : toutes les étiquettes des figures sont en anglais, avec le point décimal.
Format des figures : largeur d'une colonne IEEE (8,8 cm ≈ 3,46 po), police de 8 pt partout
(texte, graduations, légendes, annotations), PNG 300 dpi ET PDF (polices TrueType intégrées),
dans results/figures/report/. Couleurs : palette Okabe-Ito (lisible par les personnes
daltoniennes), doublée de hachures pour les barres ; cartes de chaleur séquentielles (Blues)
ou divergentes (RdBu).

Tableaux : results/metrics/table_report.csv (valeurs brutes), table_report.md (français,
virgule décimale) et table_report_en.md (anglais, point décimal). Le F1 pondéré y figure pour
permettre la comparaison avec les travaux qui rapportent un F1 pondéré. La latence vient de
results/metrics/timing.csv (python -m src.timing).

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

from src.evaluate import FIG_DIR, METRICS_DIR

OUT = FIG_DIR / "report"
WIDTH = 8.8 / 2.54  # largeur d'une colonne IEEE, en pouces
PAD = 0.03  # marge autour du cadre serré à l'enregistrement (pouces), comprise dans WIDTH
MODELS = ["rf", "svm", "cnn", "cnn_aug"]
# Noms des modèles dans les figures et le tableau anglais
LABELS = {"dummy": "Majority class", "rf": "RF", "svm": "SVM", "cnn": "1D-CNN",
          "cnn_aug": "1D-CNN + axis flips"}
# Noms des modèles dans le tableau français
LABELS_FR = {"dummy": "Classe majoritaire", "rf": "RF", "svm": "SVM", "cnn": "1D-CNN",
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
    """Nombre avec virgule décimale (tableau en français)."""
    return f"{x:.{nd}f}".replace(".", ",")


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

    Pourcentages entiers plutôt que 0.95 : à 8 pt dans une demi-colonne, deux décimales ne
    tiennent pas dans les cases. Chaque ligne somme à 100 (à l'arrondi près).
    """
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH * 0.98), sharex=True, sharey=True)
    for k, (ax, m) in enumerate(zip(axes.flat, MODELS)):
        s = summary(m, protocol)
        cm = np.array(s["confusion_matrix_counts"])
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.vectorize(lambda v: f"{100 * v:.0f}")(norm)
        sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=False,
                    annot_kws={"fontsize": 8}, square=True, linewidths=0.3, linecolor="white",
                    xticklabels=CLASSES, yticklabels=CLASSES)
        ax.set_title(f"{LABELS[m]}\npooled macro F1: {s['pooled']['f1_macro']:.2f}")
        ax.tick_params(length=0)
        ax.tick_params(axis="y", rotation=0)  # seaborn tourne parfois les étiquettes courtes
        if k % 2 == 0:
            ax.set_ylabel("True class")
        if k >= 2:
            ax.set_xlabel("Predicted class")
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
    ax.set_xticks(x, [f"Test: {s}" for s in subjects])
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.1f}" for v in np.linspace(0, 1, 6)])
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
        top.plot(h["epoch"], h["train_loss"], "-", color="#0072B2", lw=1.2, label="Training loss")
        top.plot(h["epoch"], h["val_loss"], "--", color="#D55E00", lw=1.2, label="Validation loss")
        bot.plot(h["epoch"], h["val_f1_macro"], "-", color="#009E73", lw=1.2,
                 label="Validation macro F1")
        for ax in (top, bot):
            ax.axvline(best, color="black", ls=":", lw=1)
            ax.grid(alpha=0.3)
        top.set_title(f"{LABELS[m]}\nselected epoch: {best}")
        bot.set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Weighted loss")
    axes[1, 0].set_ylabel("Val. macro F1")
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
        im = sns.heatmap(mat, annot=np.vectorize(lambda v: f"{round(v, 1) + 0.0:.1f}")(mat.to_numpy()), fmt="",
                         cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar=False,
                         annot_kws={"fontsize": 8}, linewidths=0.2, linecolor="white")
        for i in range(1, len(sensors)):
            ax.axhline(3 * i, color="black", lw=0.8)
        ax.set_title(posture)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(length=0)
        ax.tick_params(axis="x", rotation=0)
    cbar = fig.colorbar(im.collections[0], ax=axes, orientation="horizontal", fraction=0.035,
                        pad=0.04, aspect=35)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_ticklabels([f"{v:.1f}" for v in (-1, -0.5, 0, 0.5, 1)])
    cbar.set_label("Gravity component along the axis (a_axis / |a|)")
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
                      edgecolor="black", lw=0.5, label=c)
        ax.bar_label(bars, fontsize=8, rotation=90, padding=1.5)
    ax.set_xticks(x, counts.index)
    ax.set_ylabel("Number of windows")
    ax.set_ylim(0, counts.to_numpy().max() * 1.28)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              columnspacing=1.0, handlelength=1.6)
    fig.tight_layout()
    return save(fig, "class_distribution_by_subject")


# --- Tableaux du rapport ---
NOTES_FR = [
    "Moyennes sur les plis : 24 en (a), 4 en (b). F1 pondéré : F1 par classe pondéré par le",
    "support réel de chaque classe dans le pli de test. F1 « Couché » : moyenne sur les plis où",
    "la classe est définie (20 plis en (a) : les séances Drill n'ont pas de « Couché »). F1 macro",
    "pooled : calculé sur la matrice de confusion cumulée sur tous les plis. Entraînement :",
    "ajustement final par pli, réglage des hyperparamètres non compté (RF, SVM), sur 8 cœurs",
    "(RF : tous les cœurs ; SVM : 1 fil ; CNN : 4 fils PyTorch). Taille : pickle du modèle.",
    "Latence : une fenêtre brute (2 s, 42 canaux) jusqu'à la classe prédite, caractéristiques",
    "comprises pour RF et SVM, 1 fil, médiane de 5 répétitions sur 300 fenêtres ; mesurée sur",
    "les modèles du pli S1 du protocole (b) seulement (python -m src.timing).",
]
NOTES_EN = [
    "Means over folds: 24 in (a), 4 in (b). Weighted F1: per-class F1 weighted by the true",
    "support of each class in the test fold. Lie F1: mean over the folds where the class is",
    "defined (20 folds in (a): the Drill sessions contain no Lie). Pooled macro F1: computed",
    "from the confusion matrix accumulated over all folds. Training: final fit per fold,",
    "excluding hyperparameter tuning (RF, SVM), on 8 cores (RF: all cores; SVM: 1 thread;",
    "CNN: 4 PyTorch threads). Size: pickled model. Latency: one raw window (2 s, 42 channels)",
    "to predicted class, feature extraction included for RF and SVM, 1 thread, median of 5",
    "repetitions over 300 windows; measured on the models of fold S1 of protocol (b) only",
    "(python -m src.timing).",
]


def _size(b: float, lang: str) -> str:
    units = ("Mo", "ko", "o") if lang == "fr" else ("MB", "kB", "B")
    num = fr_num if lang == "fr" else (lambda x, nd: f"{x:.{nd}f}")
    if b >= 1e6:
        return f"{num(b / 1e6, 1)} {units[0]}"
    return f"{num(b / 1e3, 0)} {units[1]}" if b >= 1e3 else f"{b:.0f} {units[2]}"


def _markdown(t: pd.DataFrame, lang: str) -> str:
    """Tableau mis en forme (lang = "fr" : virgule décimale ; "en" : point décimal)."""
    num = fr_num if lang == "fr" else (lambda x, nd: f"{x:.{nd}f}")
    names = LABELS_FR if lang == "fr" else LABELS
    head = (["Modèle", "Prot.", "Exactitude", "F1 macro (moy. ± é.-t.)",
             "F1 pondéré (moy. ± é.-t.)", "F1 macro pooled", "F1 « Couché »",
             "Entraînement (s)", "Taille", "Latence (ms)"] if lang == "fr" else
            ["Model", "Prot.", "Accuracy", "Macro F1 (mean ± SD)", "Weighted F1 (mean ± SD)",
             "Pooled macro F1", "Lie F1", "Training (s)", "Size", "Latency (ms)"])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in t.itertuples():
        lat = "—" if np.isnan(r.latency_ms_S1_b_1thread) else num(r.latency_ms_S1_b_1thread, 2)
        cells = [names[r.model], f"({r.protocol})", num(r.accuracy_mean, 3),
                 f"{num(r.f1_macro_mean, 3)} ± {num(r.f1_macro_std, 3)}",
                 f"{num(r.f1_weighted_mean, 3)} ± {num(r.f1_weighted_std, 3)}",
                 num(r.pooled_f1_macro, 3), num(r.f1_Lie_mean, 3), num(r.train_time_s_mean, 1),
                 _size(r.model_size_bytes_mean, lang), lat]
        lines.append("| " + " | ".join(cells) + " |")
    notes = NOTES_FR if lang == "fr" else NOTES_EN
    return "\n".join(lines + [""] + notes) + "\n"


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
            "f1_weighted_mean": r["f1_weighted_mean"], "f1_weighted_std": r["f1_weighted_std"],
            "pooled_f1_macro": r["pooled_f1_macro"],
            "f1_Lie_mean": r["f1_Lie_mean"], "f1_Lie_n_folds": r["f1_Lie_n_folds"],
            "train_time_s_mean": r["train_time_s_mean"],
            "model_size_bytes_mean": r["model_size_bytes_mean"],
            "latency_ms_S1_b_1thread": lat.get(r["model"], np.nan) if r["protocol"] == "b" else np.nan,
        })
    t = pd.DataFrame(rows)
    t.to_csv(METRICS_DIR / "table_report.csv", index=False, float_format="%.6g")
    (METRICS_DIR / "table_report.md").write_text(_markdown(t, "fr"), encoding="utf-8")
    (METRICS_DIR / "table_report_en.md").write_text(_markdown(t, "en"), encoding="utf-8")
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
    print("Tableaux : results/metrics/table_report.csv, table_report.md, table_report_en.md")


if __name__ == "__main__":
    main()
