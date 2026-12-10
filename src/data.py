"""Chargement et prétraitement du jeu Opportunity (centrales inertielles portées, Locomotion).

Étapes : lecture des métadonnées -> sélection des canaux par nom -> vérification de la fréquence
-> valeurs manquantes (retrait des canaux trop incomplets, interpolation des trous courts)
-> filtrage passe-bas (et débruitage par ondelettes en option) -> fenêtrage par séance -> .npz.

AUCUNE normalisation ici : elle sera calculée plus tard sur l'entraînement seulement.

Usage : python -m src.data [--window 2] [--overlap 0.5] [--cutoff 10] [--wavelet] ...
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, filtfilt

DATASET_DIR = Path("data/raw/opportunity/OpportunityUCIDataset/dataset")
PROCESSED_DIR = Path("data/processed")
METRICS_DIR = Path("results/metrics")

SUBJECTS = ["S1", "S2", "S3", "S4"]
SESSIONS = ["ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill"]
IMUS = ["BACK", "RUA", "RLA", "LUA", "LLA", "L-SHOE", "R-SHOE"]
SHOES = ["L-SHOE", "R-SHOE"]

TIME_COL = "MILLISEC"
LABEL_TRACK = "Locomotion"
NULL_CODE = 0  # classe nulle : échantillon non étiqueté

# Canaux retenus par centrale (sélection par nom, jamais par numéro de colonne).
# Centrales du haut du corps (Xsens) : accélération et gyroscope, dans le repère du capteur.
# Chaussures (Sun SPOT + IMU) : on prend Body_A* et AngVelBodyFrame* (repère du corps / du
# capteur) plutôt que Nav_A* et AngVelNavFrame* (repère de navigation, lié à la Terre), parce que :
#  - c'est le même repère que les 5 autres centrales, donc des canaux de même nature ;
#  - le repère de navigation dépend d'une estimation d'orientation (fusion avec le magnétomètre),
#    sensible aux perturbations magnétiques à l'intérieur ; le repère du corps est la mesure brute ;
#  - la gravité reste visible dans Body_A*, ce qui porte l'information de posture du pied.
UPPER_CHANNELS = ["accX", "accY", "accZ", "gyroX", "gyroY", "gyroZ"]
SHOE_CHANNELS = ["Body_Ax", "Body_Ay", "Body_Az",
                 "AngVelBodyFrameX", "AngVelBodyFrameY", "AngVelBodyFrameZ"]


# ---------------------------------------------------------------------------
# Métadonnées
# ---------------------------------------------------------------------------

def read_column_names(path: Path = DATASET_DIR / "column_names.txt") -> list[str]:
    """Lit column_names.txt et retourne les noms de colonnes dans l'ordre (index 0 = colonne 1).

    Format d'une ligne : « Column: 38 InertialMeasurementUnit BACK accX; value = ..., unit = ... ».
    Le nom retenu est le texte avant le « ; ».
    """
    cols = {}
    pattern = re.compile(r"^Column:\s+(\d+)\s+([^;]+)")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.match(line.strip())
        if m:
            cols[int(m.group(1))] = m.group(2).strip()
    n = max(cols)
    if sorted(cols) != list(range(1, n + 1)):
        raise ValueError("Numérotation des colonnes non contiguë dans column_names.txt")
    return [cols[i] for i in range(1, n + 1)]


def read_label_legend(path: Path = DATASET_DIR / "label_legend.txt",
                      track: str = LABEL_TRACK) -> dict[int, str]:
    """Retourne {code: nom de classe} pour une piste d'annotation (ex. Locomotion)."""
    legend = {}
    pattern = re.compile(r"^(\d+)\s+-\s+(\S+)\s+-\s+(.+)$")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.match(line.strip())
        if m and m.group(2) == track:
            legend[int(m.group(1))] = m.group(3).strip()
    if not legend:
        raise ValueError(f"Piste {track!r} absente de label_legend.txt")
    return legend


def imu_column_names(columns: list[str]) -> dict[str, list[str]]:
    """Regroupe toutes les colonnes des 7 centrales inertielles par capteur."""
    groups = {imu: [] for imu in IMUS}
    for name in columns:
        parts = name.split()
        if len(parts) == 3 and parts[0] == "InertialMeasurementUnit" and parts[1] in groups:
            groups[parts[1]].append(name)
    return groups


def select_channels(columns: list[str]) -> list[str]:
    """Retourne les noms complets des canaux retenus (accélération + vitesse angulaire, 3 axes)."""
    groups = imu_column_names(columns)
    selected = []
    for imu in IMUS:
        wanted = SHOE_CHANNELS if imu in SHOES else UPPER_CHANNELS
        for ch in wanted:
            name = f"InertialMeasurementUnit {imu} {ch}"
            if name not in groups[imu]:
                raise ValueError(f"Canal attendu introuvable : {name}")
            selected.append(name)
    return selected


def short_name(name: str) -> str:
    """« InertialMeasurementUnit BACK accX » -> « BACK accX »."""
    return name.replace("InertialMeasurementUnit ", "")


# ---------------------------------------------------------------------------
# Lecture des séances
# ---------------------------------------------------------------------------

def load_session(subject: str, session: str, columns: list[str], channels: list[str]) -> pd.DataFrame:
    """Charge une séance : temps, canaux retenus et étiquette Locomotion (données brutes)."""
    path = DATASET_DIR / f"{subject}-{session}.dat"
    usecols = [TIME_COL, *channels, LABEL_TRACK]
    # column_names.txt contient des noms en double (capteurs d'objets) : pandas refuse names=columns.
    # On lit donc par position, mais les positions sont déduites des noms, et chaque nom utilisé
    # doit être unique pour que la correspondance soit sans ambiguïté.
    for name in usecols:
        if columns.count(name) != 1:
            raise ValueError(f"Nom de colonne absent ou ambigu : {name!r}")
    positions = [columns.index(name) for name in usecols]
    df = pd.read_csv(path, sep=r"\s+", header=None, usecols=positions,
                     na_values=["NaN"], dtype=np.float64)
    if df.shape[1] != len(usecols):
        raise ValueError(f"{path.name} : {df.shape[1]} colonnes lues, {len(usecols)} attendues")
    df = df[positions]
    df.columns = usecols
    df[LABEL_TRACK] = df[LABEL_TRACK].astype(np.int64)
    return df


def load_all(columns: list[str], channels: list[str]) -> dict[tuple[str, str], pd.DataFrame]:
    """Charge les 24 séances brutes : {(sujet, séance): DataFrame}."""
    data = {}
    for s in SUBJECTS:
        for sess in SESSIONS:
            data[(s, sess)] = load_session(s, sess, columns, channels)
    return data


# ---------------------------------------------------------------------------
# Vérifications
# ---------------------------------------------------------------------------

def sampling_report(data: dict) -> dict:
    """Estime la fréquence d'échantillonnage à partir des écarts de la colonne MILLISEC.

    Les horodatages sont arrondis à la milliseconde : les écarts alternent entre 33 et 34 ms.
    La médiane (33 ms) surestimerait la fréquence ; on utilise donc l'écart moyen.
    """
    diffs = np.concatenate([np.diff(df[TIME_COL].to_numpy()) for df in data.values()])
    mean_dt = float(np.mean(diffs))
    values, counts = np.unique(diffs, return_counts=True)
    order = np.argsort(counts)[::-1][:5]
    return {
        "mean_dt_ms": mean_dt,
        "median_dt_ms": float(np.median(diffs)),
        "fs_hz": 1000.0 / mean_dt,
        "min_dt_ms": float(diffs.min()),
        "max_dt_ms": float(diffs.max()),
        "most_common_dt_ms": {float(values[i]): int(counts[i]) for i in order},
    }


def missing_by_channel_subject(data: dict, channels: list[str]) -> pd.DataFrame:
    """% de NaN par canal (lignes) et par sujet (colonnes), toutes séances confondues."""
    out = {}
    for s in SUBJECTS:
        frames = [df[channels] for (subj, _), df in data.items() if subj == s]
        out[s] = pd.concat(frames).isna().mean() * 100
    table = pd.DataFrame(out)
    table.index = [short_name(c) for c in table.index]
    table["max"] = table[SUBJECTS].max(axis=1)
    return table


# ---------------------------------------------------------------------------
# Valeurs manquantes
# ---------------------------------------------------------------------------

def nan_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Retourne les plages [début, fin) des suites de True dans un masque booléen 1D."""
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[0::2], edges[1::2]))


def interpolate_short_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolation linéaire des trous de longueur <= max_gap, entourés de valeurs connues.

    Les trous plus longs, et ceux qui touchent le début ou la fin de la séance, restent NaN
    (contrairement à pandas.interpolate(limit=...), qui remplirait le début d'un long trou).
    """
    x = x.copy()
    n = len(x)
    for start, end in nan_runs(np.isnan(x)):
        if end - start > max_gap or start == 0 or end == n:
            continue
        left, right = x[start - 1], x[end]
        x[start:end] = np.linspace(left, right, end - start + 2)[1:-1]
    return x


# ---------------------------------------------------------------------------
# Filtrage
# ---------------------------------------------------------------------------

def wavelet_denoise(x: np.ndarray, wavelet: str = "db4", level: int | None = None) -> np.ndarray:
    """Débruitage par seuillage doux des coefficients de détail (seuil universel de Donoho).

    Le bruit est estimé par la médiane des valeurs absolues des détails les plus fins (MAD).
    """
    max_level = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    level = min(level or 4, max_level)
    if level < 1:
        return x
    coeffs = pywt.wavedec(x, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(x)))
    coeffs[1:] = [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet)[: len(x)]


def filter_signal(x: np.ndarray, fs: float, cutoff: float, order: int = 3,
                  wavelet: bool = False) -> np.ndarray:
    """Passe-bas Butterworth à phase nulle (filtfilt), appliqué segment par segment.

    filtfilt ne tolère pas les NaN : on filtre chaque segment continu de valeurs connues
    séparément. Les segments trop courts pour filtfilt (<= padlen échantillons) sont mis à NaN ;
    ils sont de toute façon plus courts qu'une fenêtre et ne produiraient aucune fenêtre valide.
    """
    b, a = butter(order, cutoff / (fs / 2), btype="low")
    padlen = 3 * max(len(a), len(b))
    y = np.full_like(x, np.nan)
    for start, end in nan_runs(~np.isnan(x)):
        if end - start <= padlen:
            continue
        seg = x[start:end]
        if wavelet:
            seg = wavelet_denoise(seg)
        y[start:end] = filtfilt(b, a, seg)
    return y


# ---------------------------------------------------------------------------
# Fenêtrage
# ---------------------------------------------------------------------------

def make_windows(signals: np.ndarray, labels: np.ndarray, win: int, step: int,
                 min_purity: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fenêtres glissantes à l'intérieur d'UNE séance.

    Étiquette = code majoritaire. Fenêtre rejetée si : majorité = classe nulle, majorité < min_purity
    de la fenêtre, ou NaN restant dans les signaux.
    Retourne (indices de début retenus, codes retenus, compte des rejets par motif).
    """
    starts_kept, codes_kept = [], []
    reasons = {"total": 0, "null": 0, "purity": 0, "nan": 0}
    nan_rows = np.isnan(signals).any(axis=1)
    for start in range(0, len(labels) - win + 1, step):
        reasons["total"] += 1
        lab = labels[start:start + win]
        codes, counts = np.unique(lab, return_counts=True)
        major = codes[np.argmax(counts)]
        if major == NULL_CODE:
            reasons["null"] += 1
        elif counts.max() / win < min_purity:
            reasons["purity"] += 1
        elif nan_rows[start:start + win].any():
            reasons["nan"] += 1
        else:
            starts_kept.append(start)
            codes_kept.append(major)
    return np.array(starts_kept, dtype=np.int64), np.array(codes_kept, dtype=np.int64), reasons


def config_name(window_s: float, overlap: float, cutoff: float, wavelet: bool) -> str:
    """Nom de fichier d'une configuration, ex. windows_2s_50.npz."""
    name = f"windows_{window_s:g}s_{round(overlap * 100)}"
    if cutoff != 10:
        name += f"_fc{cutoff:g}"
    if wavelet:
        name += "_wav"
    return name


# ---------------------------------------------------------------------------
# Pipeline complet
# ---------------------------------------------------------------------------

def preprocess(window_s: float = 2.0, overlap: float = 0.5, cutoff: float = 10.0,
               wavelet: bool = False, max_gap_s: float = 1.0, nan_threshold: float = 10.0,
               min_purity: float = 0.8, verbose: bool = True) -> Path:
    """Exécute tout le prétraitement et sauvegarde le .npz. Retourne son chemin."""
    log = print if verbose else (lambda *a, **k: None)

    # a. Métadonnées
    columns = read_column_names()
    legend = read_label_legend()
    class_codes = sorted(legend)
    class_names = [legend[c] for c in class_codes]
    code_to_idx = {c: i for i, c in enumerate(class_codes)}
    log(f"Codage {LABEL_TRACK} : {legend} (classe nulle = {NULL_CODE}, exclue)")

    # b. Colonnes des centrales inertielles, puis sélection
    log("\nColonnes des 7 centrales inertielles :")
    for imu, names in imu_column_names(columns).items():
        log(f"  {imu:7s} ({len(names)}) : " + ", ".join(n.split()[-1] for n in names))
    candidates = select_channels(columns)
    log(f"\nCanaux candidats (accélération + vitesse angulaire) : {len(candidates)}")

    data = load_all(columns, candidates)
    n_samples = sum(len(df) for df in data.values())
    log(f"24 séances chargées : {n_samples} échantillons")

    # c. Fréquence d'échantillonnage
    sr = sampling_report(data)
    fs = sr["fs_hz"]
    log(f"\nÉcart moyen entre échantillons : {sr['mean_dt_ms']:.3f} ms -> fs = {fs:.3f} Hz "
        f"(écarts observés : {sr['most_common_dt_ms']} ; min {sr['min_dt_ms']:g} ms, "
        f"max {sr['max_dt_ms']:g} ms)")
    if abs(fs - 30) > 0.5:
        raise ValueError(f"Fréquence inattendue : {fs:.2f} Hz (30 Hz attendu)")
    fs = 30.0  # valeur nominale, confirmée ci-dessus

    # d. Valeurs manquantes : retrait des canaux trop incomplets
    missing = missing_by_channel_subject(data, candidates)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    missing.round(3).to_csv(METRICS_DIR / "missing_by_channel_subject.csv", index_label="channel")
    log("\n% de NaN par canal et par sujet :")
    log(missing.round(2).to_string())
    dropped = [c for c in candidates if missing.loc[short_name(c), "max"] > nan_threshold]
    channels = [c for c in candidates if c not in dropped]
    log(f"\nSeuil : canal retiré si > {nan_threshold:g} % de NaN chez au moins un sujet "
        f"-> {len(dropped)} retirés, {len(channels)} gardés")
    if dropped:
        log("  Retirés : " + ", ".join(short_name(c) for c in dropped))

    # d (suite), e. Interpolation des trous courts puis filtrage, séance par séance
    max_gap = int(round(max_gap_s * fs))
    nan_before = nan_after_interp = total_vals = 0
    processed = {}
    for key, df in data.items():
        raw = df[channels].to_numpy()
        nan_before += int(np.isnan(raw).sum())
        total_vals += raw.size
        sig = np.column_stack([interpolate_short_gaps(raw[:, j], max_gap) for j in range(raw.shape[1])])
        nan_after_interp += int(np.isnan(sig).sum())
        sig = np.column_stack([filter_signal(sig[:, j], fs, cutoff, wavelet=wavelet)
                               for j in range(sig.shape[1])])
        processed[key] = (sig, df[LABEL_TRACK].to_numpy())
    log(f"\nValeurs manquantes sur les canaux gardés : {nan_before / total_vals * 100:.2f} % avant, "
        f"{nan_after_interp / total_vals * 100:.2f} % après interpolation (trous <= {max_gap} échantillons)")

    # f. Fenêtrage par séance (jamais à cheval sur deux séances)
    win = int(round(window_s * fs))
    step = max(1, int(round(win * (1 - overlap))))
    X, y, subj, sess = [], [], [], []
    reasons_total = {"total": 0, "null": 0, "purity": 0, "nan": 0}
    labelled_samples = covered_samples = 0
    for (s, se), (sig, lab) in processed.items():
        labelled_samples += int((lab != NULL_CODE).sum())
        starts, codes, reasons = make_windows(sig, lab, win, step, min_purity)
        # Échantillons couverts par au moins une fenêtre gardée (pour le % de données exclues)
        covered = np.zeros(len(lab), dtype=bool)
        for i in starts:
            covered[i:i + win] = True
        covered_samples += int(covered.sum())
        for k in reasons_total:
            reasons_total[k] += reasons[k]
        if len(starts):
            X.append(np.stack([sig[i:i + win] for i in starts]).astype(np.float32))
            y.append(np.array([code_to_idx[c] for c in codes], dtype=np.int64))
            subj.append(np.full(len(starts), s))
            sess.append(np.full(len(starts), se))
    X = np.concatenate(X)
    y = np.concatenate(y)
    subj = np.concatenate(subj)
    sess = np.concatenate(sess)

    kept = len(y)
    rt = reasons_total
    log(f"\nFenêtres : {win} échantillons ({window_s:g} s), pas {step} ({overlap * 100:g} % de chevauchement)")
    log(f"  Candidates : {rt['total']} ; gardées : {kept} ({kept / rt['total'] * 100:.1f} %)")
    log(f"  Rejetées : classe nulle {rt['null']} ({rt['null'] / rt['total'] * 100:.1f} %), "
        f"pureté < {min_purity * 100:g} % {rt['purity']} ({rt['purity'] / rt['total'] * 100:.1f} %), "
        f"NaN {rt['nan']} ({rt['nan'] / rt['total'] * 100:.1f} %)")
    log(f"  Échantillons étiquetés (non nuls) : {labelled_samples / n_samples * 100:.1f} % du total")
    log(f"  Échantillons bruts couverts par une fenêtre gardée : {covered_samples / n_samples * 100:.1f} % "
        f"-> {100 - covered_samples / n_samples * 100:.1f} % des données exclues au total")

    # h. Sauvegarde
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    name = config_name(window_s, overlap, cutoff, wavelet)
    out = PROCESSED_DIR / f"{name}.npz"
    np.savez_compressed(
        out, X=X, y=y, subject=subj, session=sess,
        channel_names=np.array([short_name(c) for c in channels]),
        class_names=np.array(class_names), fs=fs,
    )

    report = {
        "config": {"window_s": window_s, "overlap": overlap, "cutoff_hz": cutoff, "wavelet": wavelet,
                   "max_gap_s": max_gap_s, "nan_threshold_pct": nan_threshold, "min_purity": min_purity},
        "sampling": sr,
        "n_samples_raw": n_samples,
        "labelled_share_pct": labelled_samples / n_samples * 100,
        "covered_by_kept_windows_pct": covered_samples / n_samples * 100,
        "excluded_pct": 100 - covered_samples / n_samples * 100,
        "channels_candidate": len(candidates),
        "channels_kept": [short_name(c) for c in channels],
        "channels_dropped": [short_name(c) for c in dropped],
        "nan_pct_kept_channels_before_interp": nan_before / total_vals * 100,
        "nan_pct_kept_channels_after_interp": nan_after_interp / total_vals * 100,
        "windows": {"length_samples": win, "step_samples": step, **rt, "kept": kept},
        "class_names": class_names,
        "X_shape": list(X.shape),
    }
    (METRICS_DIR / f"preprocessing_{name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    log(f"\nSauvegardé : {out}  X{X.shape}, y{y.shape}")
    counts = pd.crosstab(pd.Series(subj, name="sujet"),
                         pd.Series(np.array(class_names)[y], name="classe"))
    log(counts.to_string())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Prétraitement Opportunity (Locomotion, IMU portées)")
    p.add_argument("--window", type=float, default=2.0, help="longueur de fenêtre en secondes")
    p.add_argument("--overlap", type=float, default=0.5, help="chevauchement (0 à <1)")
    p.add_argument("--cutoff", type=float, default=10.0, help="coupure du passe-bas (Hz)")
    p.add_argument("--wavelet", action="store_true", help="active le débruitage par ondelettes")
    p.add_argument("--max-gap", type=float, default=1.0, help="trou max interpolé (s)")
    # Seuil choisi après inspection : les NaN arrivent par capteur entier (tous les axes ensemble)
    # et le pire cas observé est 3,6 % (S2, dû à S2-ADL1). À 10 %, aucun canal n'est retiré :
    # retirer un capteur coûterait toute son information pour récupérer très peu de fenêtres,
    # alors qu'exclure les fenêtres touchées par un trou ne coûte que quelques pour cent.
    p.add_argument("--nan-threshold", type=float, default=10.0,
                   help="%% de NaN max (chez le pire sujet) pour garder un canal")
    p.add_argument("--purity", type=float, default=0.8, help="part min de la classe majoritaire")
    a = p.parse_args()
    preprocess(a.window, a.overlap, a.cutoff, a.wavelet, a.max_gap, a.nan_threshold, a.purity)


if __name__ == "__main__":
    main()
