"""Figure 1 du rapport : schéma du système et des protocoles d'évaluation (étape 8).

Dessiné avec matplotlib seulement, en anglais (le rapport est rédigé en anglais), sur la
largeur d'une double colonne IEEE (18 cm), police de 8 pt au minimum, PNG 300 dpi et PDF dans
results/figures/report/. Toutes les valeurs écrites dans le schéma viennent du code ou des
fichiers de résultats (rien n'est inventé) :
  - 30 Hz, 42 canaux, 19 207 fenêtres de 60 × 42 : preprocessing_windows_2s_50.json ;
  - passe-bas Butterworth d'ordre 3 à phase nulle (filtfilt), 10 Hz : src/data.py ;
  - 763 caractéristiques : src/features.py ; 105 028 paramètres : src/deep.py ;
  - interpolation des trous <= 1 s : src/data.py. En pratique, tous les trous de valeurs
    manquantes touchent le début ou la fin d'une séance et ne sont donc pas interpolés : ce
    sont les fenêtres contenant des NaN qui sont rejetées. Le schéma l'indique.
En bas : les deux protocoles, illustrés par une grille sujets × séances (un pli d'exemple).
Couleurs Okabe-Ito, doublées de hachures pour le test (lisible en niveaux de gris).

Usage : python -m src.diagram
"""

import json

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from src.evaluate import FIG_DIR, METRICS_DIR

OUT = FIG_DIR / "report"
W_CM, H_CM = 18.0, 11.6  # largeur d'une double colonne IEEE ; hauteur choisie pour le contenu
FS = 8  # taille de police minimale (pt)

# Couleurs (Okabe-Ito) : prétraitement, branche classique, branche profonde, sortie
C_PRE, C_A, C_B, C_OUT = "#F0F0F0", "#FBE3B3", "#CDE8F6", "#D5EFE5"
C_TRAIN, C_TEST = "#56B4E9", "#E69F00"

plt.rcParams.update({"font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42})


BOXES = []  # (patch, textes) : pour vérifier qu'aucun texte ne déborde de sa boîte


def box(ax, x, y, w, h, title, body, color):
    """Boîte arrondie : titre en gras, puis lignes de texte. (x, y) = coin inférieur gauche, cm."""
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                           fc=color, ec="black", lw=0.8)
    ax.add_patch(patch)
    t1 = ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=FS,
                 fontweight="bold")
    t2 = ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=FS,
                 linespacing=1.15)
    BOXES.append((patch, (t1, t2)))


def check_overflow(fig) -> list[str]:
    """Textes qui dépassent de leur boîte (marge de 1 pt), après rendu."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for patch, texts in BOXES:
        pb = patch.get_window_extent(r)
        for t in texts:
            tb = t.get_window_extent(r)
            if tb.x0 < pb.x0 + 1 or tb.x1 > pb.x1 - 1 or tb.y0 < pb.y0 + 1 or tb.y1 > pb.y1 - 1:
                bad.append(t.get_text().split("\n")[0])
    return bad


def arrow(ax, p, q, label=None, label_pos="above"):
    """Flèche de p vers q (cm), avec une étiquette éventuelle (forme des données)."""
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color="black", shrinkA=0, shrinkB=0))
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        dy = 0.12 if label_pos == "above" else -0.12
        ax.text(mx, my + dy, label, ha="center", va="bottom" if dy > 0 else "top",
                fontsize=FS, style="italic")


def protocol_grid(ax, x0, y0, test, train, title, subtitle):
    """Grille sujets × séances : apprentissage, test, non utilisé, pour un pli d'exemple."""
    subjects = ["S1", "S2", "S3", "S4"]
    sessions = ["ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill"]
    cw, ch = 0.95, 0.42
    ax.text(x0, y0 + 4 * ch + 1.05, title, ha="left", va="bottom", fontsize=FS,
            fontweight="bold")
    ax.text(x0, y0 + 4 * ch + 0.98, subtitle, ha="left", va="top", fontsize=FS,
            linespacing=1.15)
    gx = x0 + 0.65
    for j, se in enumerate(sessions):
        ax.text(gx + (j + 0.5) * cw, y0 + 4 * ch + 0.06, se, ha="center", va="bottom", fontsize=FS)
    for i, s in enumerate(subjects):
        yy = y0 + (3 - i) * ch
        ax.text(gx - 0.1, yy + ch / 2, s, ha="right", va="center", fontsize=FS)
        for j, se in enumerate(sessions):
            if (s, se) in test:
                kw = dict(fc=C_TEST, hatch="///")
            elif (s, se) in train:
                kw = dict(fc=C_TRAIN)
            else:
                kw = dict(fc="white")
            ax.add_patch(Rectangle((gx + j * cw, yy), cw, ch, ec="black", lw=0.5, **kw))


def main() -> None:
    prep = json.loads((METRICS_DIR / "preprocessing_windows_2s_50.json").read_text(encoding="utf-8"))
    n_win, T, C = prep["X_shape"]
    cfg = prep["config"]

    cm = 1 / 2.54
    fig = plt.figure(figsize=(W_CM * cm, H_CM * cm))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W_CM)
    ax.set_ylim(0, H_CM)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- Ligne 1 : prétraitement ---
    # Textes courts : à 8 pt, une boîte de 3,2 cm contient environ 22 caractères par ligne.
    y1, h1, gap = 9.2, 2.25, 0.4
    w1 = (W_CM - 0.6 - 4 * gap) / 5
    xs = [0.3 + k * (w1 + gap) for k in range(5)]
    box(ax, xs[0], y1, w1, h1, "Opportunity",
        "4 subjects,\n6 sessions each\n7 IMUs, 30 Hz", C_PRE)
    box(ax, xs[1], y1, w1, h1, "Channel selection",
        "5 IMUs + 2 shoes\n3-axis acc. + gyro.\n" + f"{C} channels", C_PRE)
    box(ax, xs[2], y1, w1, h1, "Missing values",
        f"gaps ≤ {cfg['max_gap_s']:g} s\ninterpolated;\nwindows with NaN\ndiscarded", C_PRE)
    box(ax, xs[3], y1, w1, h1, "Low-pass filter",
        f"Butterworth, {cfg['cutoff_hz']:g} Hz\norder 3, zero-phase", C_PRE)
    box(ax, xs[4], y1, w1, h1, "Sliding windows",
        f"{cfg['window_s']:g} s ({T} samples)\n{cfg['overlap'] * 100:.0f} % overlap\n"
        f"majority ≥ {cfg['min_purity'] * 100:.0f} %\nNull class excluded", C_PRE)
    ym = y1 + h1 / 2
    for k in range(4):
        arrow(ax, (xs[k] + w1, ym), (xs[k + 1], ym))

    # --- Ligne 2 : deux branches ---
    yA, yB, h2 = 6.95, 4.85, 1.9
    x_in, w_in = 0.3, 2.3
    x2, w2 = 4.0, 3.6
    x3, w3 = 9.1, 3.6
    x_out, w_out = 14.2, W_CM - 0.3 - 14.2
    y_in = yB + 0.3
    box(ax, x_in, y_in, w_in, yA + h2 - y_in - 0.3, "Windows",
        f"{n_win:,}\nwindows of\n{T} × {C}\n(samples ×\nchannels)", C_PRE)
    # Connecteur de la ligne 1 vers l'entrée de la ligne 2 (coude)
    xc = xs[4] + w1 / 2
    ybus = y1 - 0.3
    ax.plot([xc, xc], [y1, ybus], color="black", lw=0.9)
    ax.plot([xc, x_in + w_in / 2], [ybus, ybus], color="black", lw=0.9)
    arrow(ax, (x_in + w_in / 2, ybus), (x_in + w_in / 2, yA + h2 - 0.3))

    box(ax, x2, yA, w2, h2, "(A) Features",
        "time & frequency stats\n|acc|, |gyro|\nroll / pitch\naxis correlations", C_A)
    box(ax, x3, yA, w3, h2, "RF / SVM (RBF)",
        "class-balanced\ngrid search on\ntraining subjects\n(GroupKFold)", C_A)
    box(ax, x2, yB, w2, h2, "(B) z-score",
        "per channel, using\nmean / SD of the\ntraining fold only", C_B)
    box(ax, x3, yB, w3, h2, "1D-CNN",
        "3 × (Conv, BN, ReLU)\nGAP, dropout\n105k parameters\naxis flips (train only)", C_B)
    box(ax, x_out, yB + 0.3, w_out, yA + h2 - yB - 0.6, "Output",
        "4 classes:\nStand / Walk\nSit / Lie\n\nmacro & weighted F1\nconfusion matrices\ncompute time",
        C_OUT)

    yAm, yBm = yA + h2 / 2, yB + h2 / 2
    xi = x_in + w_in
    arrow(ax, (xi, yAm), (x2, yAm), f"{T} × {C}")
    arrow(ax, (xi, yBm), (x2, yBm), f"{T} × {C}")
    arrow(ax, (x2 + w2, yAm), (x3, yAm), "763")
    arrow(ax, (x2 + w2, yBm), (x3, yBm), f"{C} × {T}")
    arrow(ax, (x3 + w3, yAm), (x_out, yAm))
    arrow(ax, (x3 + w3, yBm), (x_out, yBm))

    # --- Ligne 3 : protocoles d'évaluation ---
    ax.plot([0.3, W_CM - 0.3], [4.45, 4.45], color="0.6", lw=0.6, ls="--")
    sessions = ["ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill"]
    subjects = ["S1", "S2", "S3", "S4"]
    protocol_grid(
        ax, 0.3, 0.75, test={("S1", "ADL1")},
        train={("S1", se) for se in sessions[1:]},
        title="(a) Subject-dependent: leave one session out",
        subtitle="one model per subject; 6 folds per subject, 24 folds\n"
                 "example fold: test S1-ADL1, train S1-ADL2…Drill")
    protocol_grid(
        ax, 9.3, 0.75, test={("S3", se) for se in sessions},
        train={(s, se) for s in subjects if s != "S3" for se in sessions},
        title="(b) Subject-independent: leave one subject out",
        subtitle="4 folds; hyperparameters and early stopping use\n"
                 "training data only. Example fold: test S3")
    handles = [Patch(fc=C_TRAIN, ec="black", lw=0.5, label="training"),
               Patch(fc=C_TEST, ec="black", lw=0.5, hatch="///", label="test"),
               Patch(fc="white", ec="black", lw=0.5, label="not used in this fold")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
              frameon=False, fontsize=FS, handlelength=1.6, columnspacing=1.5,
              bbox_transform=ax.transAxes)

    bad = check_overflow(fig)
    if bad:
        raise SystemExit(f"Texte qui déborde de sa boîte : {bad}")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(OUT / f"system_overview.{ext}", **kw)
    plt.close(fig)
    print(f"Schéma : {OUT / 'system_overview.png'} et .pdf ({W_CM:g} × {H_CM:g} cm)")


if __name__ == "__main__":
    main()
