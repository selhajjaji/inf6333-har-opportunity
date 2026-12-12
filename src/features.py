"""Caractéristiques manuelles pour l'approche classique (étape 3).

Entrée : les fenêtres de src.data (X de forme (n, T, C), signaux filtrés, NON normalisés).
Sortie : une matrice F (n, d) et la liste des noms des d caractéristiques.

Familles de caractéristiques :
  1. statistiques temporelles par canal (10) ;
  2. statistiques fréquentielles par canal (3) ;
  3. mêmes 13 statistiques sur la norme de l'accélération et sur la norme de la vitesse angulaire,
     capteur par capteur ;
  4. roulis et tangage de chaque capteur, estimés à partir de la direction de la gravité ;
  5. corrélations entre les axes de l'accélération de chaque capteur.

Tout est vectorisé sur l'axe des fenêtres. La seule boucle Python porte sur les 7 capteurs,
jamais sur les fenêtres. On ne combine JAMAIS des canaux de capteurs différents : les unités
(accélération, et surtout vitesse angulaire) diffèrent entre les centrales Xsens et les chaussures.

Usage : python -m src.features [--npz data/processed/windows_2s_50.npz]
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew

from src.utils import set_seed

PROCESSED_DIR = Path("data/processed")

# Préfixes des canaux d'accélération et de vitesse angulaire (centrales du haut / chaussures)
ACC_PREFIXES = ("acc", "Body_A")
GYRO_PREFIXES = ("gyro", "AngVel")

STAT_NAMES = ["mean", "std", "min", "max", "median", "iqr", "rms", "skew", "kurt", "mean_cross",
              "dom_freq", "spec_energy", "spec_entropy"]


def _time_stats(S: np.ndarray) -> list[np.ndarray]:
    """Statistiques temporelles de S (n, T, k), calculées le long de T -> 10 tableaux (n, k).

    - moyenne : niveau continu. Pour l'accélération, c'est surtout la projection de la gravité,
      donc l'orientation du segment du corps (debout, assis, couché) ;
    - écart-type, min, max, écart interquartile : amplitude du mouvement (marche >> postures
      statiques). L'écart interquartile est moins sensible aux pics isolés que min et max ;
    - médiane : niveau robuste aux pics (un geste bref pendant une posture) ;
    - RMS : énergie totale, gravité comprise ;
    - asymétrie, aplatissement : forme de la distribution (impacts du talon à la marche, pics
      brefs) ;
    - passages par la moyenne : grossièrement la fréquence d'oscillation (cadence de la marche).
    """
    mean = S.mean(axis=1)
    std = S.std(axis=1)
    q25, med, q75 = np.percentile(S, [25, 50, 75], axis=1)
    rms = np.sqrt((S ** 2).mean(axis=1))
    # Signal constant : asymétrie et aplatissement non définis (NaN) -> 0, valeur d'une
    # distribution sans forme particulière.
    sk = np.nan_to_num(skew(S, axis=1), nan=0.0)
    ku = np.nan_to_num(kurtosis(S, axis=1), nan=0.0)
    centred = S - mean[:, None, :]
    signs = np.signbit(centred)
    crossings = (signs[:, 1:, :] != signs[:, :-1, :]).sum(axis=1).astype(np.float64)
    return [mean, std, S.min(axis=1), S.max(axis=1), med, q75 - q25, rms, sk, ku, crossings]


def _freq_stats(S: np.ndarray, fs: float) -> list[np.ndarray]:
    """Statistiques fréquentielles de S (n, T, k) -> 3 tableaux (n, k).

    La moyenne de la fenêtre est retirée avant la FFT, et la composante continue est ignorée :
    sinon la gravité dominerait toujours, et la fréquence dominante vaudrait 0 Hz.
    - fréquence dominante : pic du spectre (cadence des pas pendant la marche, environ 1 à 2 Hz) ;
    - énergie spectrale : puissance moyenne du signal centré. Par Parseval, elle est proche de la
      variance ; on la garde quand même pour avoir le jeu de caractéristiques fréquentielles usuel ;
    - entropie spectrale (normalisée entre 0 et 1) : faible si l'énergie se concentre sur
      quelques fréquences (marche périodique), élevée si le spectre est plat (bruit, posture
      immobile).
    Résolution : fs / T, soit 0,5 Hz pour des fenêtres de 2 s à 30 Hz.
    """
    T = S.shape[1]
    centred = S - S.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centred, axis=1)) ** 2 / T  # (n, T//2 + 1, k)
    power = power[:, 1:, :]  # sans la composante continue
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)[1:]
    total = power.sum(axis=1)
    has_power = total > 0
    dom = np.where(has_power, freqs[np.argmax(power, axis=1)], 0.0)
    energy = total / T
    p = power / np.where(has_power, total, 1.0)[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1) / np.log(len(freqs))
    ent = np.where(has_power, ent, 0.0)
    return [dom, energy, ent]


def _all_stats(S: np.ndarray, fs: float) -> np.ndarray:
    """13 statistiques par colonne de S (n, T, k) -> (n, k, 13), dans l'ordre de STAT_NAMES."""
    return np.stack(_time_stats(S) + _freq_stats(S, fs), axis=-1)


def _sensor_groups(channel_names: list[str]) -> dict[str, dict[str, list[int]]]:
    """{capteur: {"acc": [3 indices], "gyro": [3 indices]}}, dans l'ordre d'apparition."""
    groups: dict[str, dict[str, list[int]]] = {}
    for j, name in enumerate(channel_names):
        sensor, ch = name.split(" ", 1)
        g = groups.setdefault(sensor, {"acc": [], "gyro": []})
        if ch.startswith(ACC_PREFIXES):
            g["acc"].append(j)
        elif ch.startswith(GYRO_PREFIXES):
            g["gyro"].append(j)
        else:
            raise ValueError(f"Canal ni accélération ni vitesse angulaire : {name!r}")
    for sensor, g in groups.items():
        if len(g["acc"]) != 3 or len(g["gyro"]) != 3:
            raise ValueError(f"{sensor} : 3 axes d'accélération et 3 de vitesse angulaire attendus")
    return groups


def _axis_correlations(A: np.ndarray) -> np.ndarray:
    """Corrélations de Pearson entre les axes (x,y), (x,z), (y,z) de A (n, T, 3) -> (n, 3).

    Une corrélation forte entre deux axes signale un mouvement dans un plan précis (balancement
    du bras ou de la jambe pendant la marche). Axe constant : corrélation non définie -> 0.
    """
    c = A - A.mean(axis=1, keepdims=True)
    sd = np.sqrt((c ** 2).sum(axis=1))  # (n, 3)
    out = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        num = (c[:, :, i] * c[:, :, j]).sum(axis=1)
        den = sd[:, i] * sd[:, j]
        out.append(np.divide(num, den, out=np.zeros_like(num), where=den > 0))
    return np.stack(out, axis=1)


def _roll_pitch(A: np.ndarray) -> np.ndarray:
    """Roulis et tangage (radians) estimés à partir de l'accélération moyenne de A (n, T, 3).

    Sur 2 s, la moyenne de l'accélération est dominée par la gravité : sa direction dans le
    repère du capteur donne l'inclinaison du segment du corps (approche inspirée de
    Davila et al., 2017). Roulis = atan2(ay, az), tangage = atan2(-ax, sqrt(ay² + az²)).
    Le lacet n'est pas observable avec la gravité seule (rotation autour de la verticale), on ne
    le calcule donc pas. Ces angles devraient séparer les postures statiques : la cuisse, le pied
    et le tronc n'ont pas la même inclinaison debout, assis et couché. Ce sont des rapports
    d'accélérations, donc ils ne dépendent pas des unités, qui diffèrent d'un capteur à l'autre.
    """
    m = A.mean(axis=1)
    ax, ay, az = m[:, 0], m[:, 1], m[:, 2]
    roll = np.arctan2(ay, az)
    pitch = np.arctan2(-ax, np.sqrt(ay ** 2 + az ** 2))
    return np.stack([roll, pitch], axis=1)


def extract_features(X: np.ndarray, channel_names, fs: float = 30) -> tuple[np.ndarray, list[str]]:
    """Calcule les caractéristiques manuelles de toutes les fenêtres.

    X : (n, T, C), signaux filtrés non normalisés ; channel_names : C noms « CAPTEUR canal ».
    Retourne F (n, d) en float64 et la liste des d noms. Ordre : capteur par capteur, et pour
    chaque capteur ses 6 canaux, |acc|, |gyro|, roulis/tangage, corrélations.
    """
    channel_names = [str(c) for c in channel_names]
    if X.ndim != 3 or X.shape[2] != len(channel_names):
        raise ValueError(f"X doit être (n, T, {len(channel_names)}), reçu {X.shape}")
    if np.isnan(X).any():
        raise ValueError("X contient des NaN : les fenêtres incomplètes doivent être exclues avant")

    blocks, names = [], []
    # Boucle sur les 7 capteurs seulement (mémoire bornée : une copie float64 de 6 canaux)
    for sensor, g in _sensor_groups(channel_names).items():
        idx = g["acc"] + g["gyro"]
        S = X[:, :, idx].astype(np.float64)
        A, G = S[:, :, :3], S[:, :, 3:]

        # 1-2. Statistiques temporelles et fréquentielles de chacun des 6 canaux
        st = _all_stats(S, fs)  # (n, 6, 13)
        blocks.append(st.reshape(len(X), -1))
        names += [f"{channel_names[j]}__{s}" for j in idx for s in STAT_NAMES]

        # 3. Normes : indépendantes de l'orientation du capteur sur le corps, donc plus robustes
        #    au placement d'une personne à l'autre. |acc| mesure l'intensité totale du mouvement
        #    (gravité comprise), |gyro| la vitesse de rotation totale du segment.
        norms = np.stack([np.linalg.norm(A, axis=2), np.linalg.norm(G, axis=2)], axis=2)
        st = _all_stats(norms, fs)  # (n, 2, 13)
        blocks.append(st.reshape(len(X), -1))
        names += [f"{sensor} {n}__{s}" for n in ("|acc|", "|gyro|") for s in STAT_NAMES]

        # 4. Orientation par rapport à la gravité
        blocks.append(_roll_pitch(A))
        names += [f"{sensor} roll", f"{sensor} pitch"]

        # 5. Corrélations entre les axes de l'accélération
        blocks.append(_axis_correlations(A))
        names += [f"{sensor} corr_acc_{p}" for p in ("xy", "xz", "yz")]

    F = np.concatenate(blocks, axis=1)
    if not np.isfinite(F).all():
        raise ValueError("Caractéristiques non finies : vérifier les fenêtres d'entrée")
    return F, names


def main() -> None:
    p = argparse.ArgumentParser(description="Extraction des caractéristiques manuelles")
    p.add_argument("--npz", type=Path, default=PROCESSED_DIR / "windows_2s_50.npz")
    a = p.parse_args()
    set_seed(42)

    d = np.load(a.npz)
    t0 = time.perf_counter()
    F, names = extract_features(d["X"], d["channel_names"], fs=float(d["fs"]))
    dt = time.perf_counter() - t0
    out = a.npz.with_name(a.npz.name.replace("windows_", "features_"))
    np.savez_compressed(out, F=F, y=d["y"], subject=d["subject"], session=d["session"],
                        feature_names=np.array(names), class_names=d["class_names"])
    print(f"{F.shape[1]} caractéristiques pour {F.shape[0]} fenêtres en {dt:.1f} s -> {out}")


if __name__ == "__main__":
    main()
