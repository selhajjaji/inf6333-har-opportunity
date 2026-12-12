"""Diagnostic de l'orientation des capteurs (étape 6), sujet par sujet.

Sur une posture statique, l'accélération moyenne d'une fenêtre est dominée par la gravité : sa
direction dans le repère du capteur révèle le montage du capteur (et la posture du segment).
On calcule, pour chaque sujet, chaque capteur et chaque axe, l'accélération moyenne pendant
« Stand » et pendant « Lie », ainsi que le roulis et le tangage (mêmes formules que
src/features.py) de la direction moyenne de la gravité.

En complément, pour les vitesses angulaires (moyenne ≈ 0 sur une posture statique, donc
inutilisable), on calcule l'asymétrie (skewness) de chaque axe pendant « Walk » : si un axe est
inversé, le signe de son asymétrie s'inverse aussi.

Les étiquettes servent ici au DIAGNOSTIC seulement : rien de ce script n'est utilisé pour
l'entraînement.

Sorties :
  results/metrics/orientation_by_subject.csv : une ligne par (sujet, posture, capteur, grandeur)
  results/figures/orientation_by_subject.png : cartes de chaleur sujet × capteur-axe

Usage : python -m src.orientation [--windows data/processed/windows_2s_50.npz]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import skew

from src.evaluate import FIG_DIR, FR, METRICS_DIR
from src.features import _sensor_groups
from src.utils import set_seed

AXES = "XYZ"


def orientation_table(X, y, subject, channel_names, class_names) -> pd.DataFrame:
    """Accélération moyenne par axe, norme, roulis et tangage pendant Stand et Lie ;
    asymétrie des vitesses angulaires pendant Walk. Format long."""
    groups = _sensor_groups(channel_names)
    rows = []
    for s in np.unique(subject):
        for posture in ("Stand", "Lie"):
            sel = (subject == s) & (y == class_names.index(posture))
            for sensor, g in groups.items():
                # Moyenne par fenêtre (gravité), puis moyenne et écart-type entre fenêtres
                m = X[sel][:, :, g["acc"]].mean(axis=1)  # (n, 3)
                mu = m.mean(axis=0)
                base = {"subject": s, "posture": posture, "sensor": sensor, "n_windows": len(m)}
                for k in range(3):
                    rows.append(base | {"quantity": f"acc{AXES[k]}", "value": mu[k],
                                        "sd_between_windows": m[:, k].std(ddof=1)})
                norm = np.linalg.norm(mu)
                rows.append(base | {"quantity": "|acc moyenne|", "value": norm})
                for k in range(3):
                    rows.append(base | {"quantity": f"gravity_dir{AXES[k]}", "value": mu[k] / norm})
                roll = np.degrees(np.arctan2(mu[1], mu[2]))
                pitch = np.degrees(np.arctan2(-mu[0], np.hypot(mu[1], mu[2])))
                rows.append(base | {"quantity": "roll_deg", "value": roll})
                rows.append(base | {"quantity": "pitch_deg", "value": pitch})
        sel = (subject == s) & (y == class_names.index("Walk"))
        for sensor, g in groups.items():
            for k, j in enumerate(g["gyro"]):
                rows.append({"subject": s, "posture": "Walk", "sensor": sensor,
                             "n_windows": int(sel.sum()), "quantity": f"gyro{AXES[k]}_skew",
                             "value": float(skew(X[sel][:, :, j].ravel()))})
    return pd.DataFrame(rows)


def plot_orientation(df: pd.DataFrame, out: Path) -> None:
    """Direction de la gravité (composante / norme, entre -1 et 1) : sujet × capteur-axe,
    un panneau par posture. Normaliser par la norme rend les capteurs comparables entre eux."""
    sensors = list(dict.fromkeys(df["sensor"]))
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.2))
    for ax, posture in zip(axes, ("Stand", "Lie")):
        d = df[(df["posture"] == posture) & df["quantity"].str.startswith("gravity_dir")]
        d = d.assign(col=d["sensor"] + " " + d["quantity"].str[-1])
        mat = d.pivot(index="subject", columns="col", values="value")
        mat = mat[[f"{s} {a}" for s in sensors for a in AXES]]
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                    annot_kws={"fontsize": 6.5}, cbar_kws={"label": "a_axe / |a|"})
        for i in range(1, len(sensors)):
            ax.axvline(3 * i, color="black", lw=1)
        ax.set_title(f"{FR[posture]} ({posture}) : direction moyenne de la gravité "
                     f"dans le repère de chaque capteur", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("Sujet")
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Diagnostic de l'orientation des capteurs par sujet")
    p.add_argument("--windows", type=Path, default=Path("data/processed/windows_2s_50.npz"))
    a = p.parse_args()
    set_seed(42)
    d = np.load(a.windows)
    X, y, subject = d["X"], d["y"], d["subject"]
    names = [str(c) for c in d["channel_names"]]
    classes = [str(c) for c in d["class_names"]]

    df = orientation_table(X, y, subject, names, classes)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS_DIR / "orientation_by_subject.csv", index=False, float_format="%.6g")
    plot_orientation(df, FIG_DIR / "orientation_by_subject.png")

    pd.set_option("display.width", 250)
    for posture in ("Stand", "Lie"):
        t = df[(df["posture"] == posture)
               & df["quantity"].isin(["accX", "accY", "accZ", "roll_deg", "pitch_deg"])]
        print(f"\n{posture} : accélération moyenne (unités brutes) et angles (degrés)")
        print(t.pivot_table(index=["sensor", "quantity"], columns="subject", values="value",
                            sort=False).round(0).to_string())
    print("\nWalk : asymétrie des vitesses angulaires")
    t = df[df["posture"] == "Walk"]
    print(t.pivot_table(index=["sensor", "quantity"], columns="subject", values="value",
                        sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
