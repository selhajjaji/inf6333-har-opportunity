"""Approche profonde (étape 5) : 1D-CNN sur les fenêtres de signaux bruts, entraîné sur CPU.

Le modèle est enveloppé dans une classe à l'interface scikit-learn (fit / predict) pour être
évalué par src.evaluate.run_protocol, avec exactement les mêmes plis et les mêmes mesures que
la RF et le SVM (étape 3).

Entrée : data/processed/windows_2s_50.npz, X (n, 60, 42) transposé en (n, 42, 60) : PyTorch
attend (lot, canaux, temps) pour Conv1d.

Validation interne PAR GROUPES : dans chaque pli, une séance ADL des séances d'entraînement est
tirée (graine 42) et sert à l'arrêt précoce. Les séances Drill sont exclues du tirage parce
qu'elles n'ont aucune fenêtre « Lie » (le F1 macro de validation serait calculé sans cette
classe). Dans le protocole (b), le groupe tiré est une séance (sujet, séance) d'un des 3 sujets
d'entraînement : la validation mesure donc une généralisation à une nouvelle séance d'un sujet
connu, pas à une nouvelle personne. Le test n'est jamais utilisé, ni pour l'arrêt précoce, ni
pour la normalisation, ni pour aucun autre choix.

Hyperparamètres fixés a priori, SANS grille de recherche. Raison : pour la RF et le SVM, le
réglage fait dans (b) puis réutilisé dans (a) a introduit une fuite légère vers (a) (les
validations internes de (b) couvrent les 4 sujets, donc les séances de test de (a)). Avec des
valeurs fixées avant toute expérience, aucun résultat de test ou de validation d'un autre pli
n'influence le modèle, dans (a) comme dans (b). Le seul choix guidé par les données est
l'époque d'arrêt, prise sur la séance de validation interne du pli. Contrepartie : le CNN
n'est pas réglé, ce qui peut le désavantager face à la RF et au SVM.

Augmentation par inversion d'axes (étape 6, option --augment, modèle « cnn_aug ») : voir
flip_groups et CNNClassifier.fit. Sans l'option, l'entraînement est identique à l'étape 5.

Usage :
  python -m src.deep --time-one-fold   # chronomètre un pli de (b) et estime la durée totale
  python -m src.deep                   # modèle « cnn » : protocoles (a) et (b), courbes, synthèse
  python -m src.deep --augment         # modèle « cnn_aug » : idem, avec inversions d'axes
  python -m src.deep [--augment] --seed 0 --protocols b --out-dir results/seeds/seed_0
                                       # autre graine, (b) seulement, sans rien écraser
"""

import argparse
import copy
import io
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on sauvegarde seulement les figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import (FIG_DIR, METRICS_DIR, fold_metrics, protocol_splits, run_protocol,
                          summary_row)
from src.features import _sensor_groups
from src.utils import set_seed

SEED = 42

# Hyperparamètres fixés a priori (voir l'en-tête : pas de grille)
HPARAMS = {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 50,
           "patience": 8, "dropout": 0.5}

# Probabilité d'inverser chaque axe de chaque capteur, par fenêtre (augmentation, étape 6)
FLIP_P = 0.2

# Plis dont on trace les courbes d'apprentissage (un par protocole)
CURVE_FOLDS = {"a": "S1-ADL1", "b": "S3"}


def make_deterministic() -> None:
    """Algorithmes déterministes de PyTorch (erreur si une opération n'en a pas)."""
    torch.use_deterministic_algorithms(True)


class CNN1D(nn.Module):
    """1D-CNN : 3 blocs convolutifs, pooling moyen global, dropout, couche linéaire."""

    def __init__(self, n_channels: int, n_classes: int, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            # Bloc 1 : 64 filtres de 5 échantillons (~0,17 s à 30 Hz) combinent les 42 canaux et
            # détectent des motifs locaux courts (impacts du pas, transitions de posture).
            # BatchNorm stabilise l'apprentissage ; ReLU apporte la non-linéarité.
            nn.Conv1d(n_channels, 64, kernel_size=5, padding="same"),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            # Sous-échantillonnage par 2 (60 -> 30 pas) : un peu d'invariance au décalage
            # temporel et un champ réceptif plus large pour les blocs suivants.
            nn.MaxPool1d(2),
            # Bloc 2 : 128 filtres, motifs de plus haut niveau sur un horizon plus long.
            nn.Conv1d(64, 128, kernel_size=5, padding="same"),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 30 -> 15 pas
            # Bloc 3 : 128 filtres de 3, raffine les motifs sans réduire davantage la durée.
            nn.Conv1d(128, 128, kernel_size=3, padding="same"),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        # Pooling moyen global : une valeur par filtre, quelle que soit la position du motif
        # dans la fenêtre ; beaucoup moins de paramètres qu'une couche dense sur 128 × 15.
        self.pool = nn.AdaptiveAvgPool1d(1)
        # Dropout : régularisation contre le sur-apprentissage (petit jeu de données).
        self.dropout = nn.Dropout(dropout)
        # Classifieur linéaire vers les 4 classes (logits ; softmax inclus dans la perte).
        self.head = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(self.features(x)).squeeze(-1)
        return self.head(self.dropout(z))


def n_parameters(module: nn.Module) -> int:
    """Nombre de paramètres entraînables."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def state_dict_bytes(module: nn.Module) -> int:
    """Taille du state_dict sérialisé avec torch.save (octets)."""
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.getbuffer().nbytes


def pick_validation_group(groups: np.ndarray, seed: int = SEED) -> str:
    """Tire une séance ADL parmi les groupes d'entraînement (jamais une séance Drill)."""
    candidates = sorted(g for g in np.unique(groups) if "Drill" not in g)
    return str(np.random.default_rng(seed).choice(candidates))


def flip_groups(channel_names: list[str]) -> np.ndarray:
    """Indice d'axe-capteur de chaque canal : (capteur i, axe k) -> 3 i + k.

    L'accélération et la vitesse angulaire d'un même axe d'un même capteur reçoivent le même
    indice : elles sont inversées ensemble. 7 capteurs × 3 axes = 21 groupes pour 42 canaux.
    """
    groups = np.empty(len(channel_names), dtype=np.int64)
    for i, g in enumerate(_sensor_groups(channel_names).values()):
        for k in range(3):
            groups[g["acc"][k]] = groups[g["gyro"][k]] = 3 * i + k
    return groups


class CNNClassifier:
    """Enveloppe fit / predict d'un CNN1D, compatible avec run_protocol.

    groups : un identifiant de séance par fenêtre d'entraînement (même ordre que X dans fit),
    utilisé pour isoler la séance de validation interne.
    flip_groups : si fourni (sortie de flip_groups()), active l'augmentation par inversion
    d'axes, pendant l'entraînement seulement, avec la probabilité flip_p.
    """

    def __init__(self, groups: np.ndarray, n_classes: int = 4, seed: int = SEED,
                 flip_groups: np.ndarray | None = None, flip_p: float = FLIP_P,
                 val_seed: int = SEED, **hp):
        self.groups = np.asarray(groups)
        self.n_classes = n_classes
        # seed : initialisation, ordre des lots et inversions d'axes. val_seed : tirage de la
        # séance de validation, gardé à 42 quand on fait varier seed, pour mesurer la seule
        # variabilité de l'entraînement (même séance de validation que la référence).
        self.seed = seed
        self.val_seed = val_seed
        self.flip_groups = flip_groups
        self.flip_p = flip_p
        self.hp = HPARAMS | hp

    # --- prétraitement ---
    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        """(n, T, C) -> (n, C, T), normalisé avec la moyenne et l'écart-type de l'entraînement."""
        Xn = (X - self.mean_) / self.std_
        return torch.from_numpy(np.ascontiguousarray(Xn.transpose(0, 2, 1), dtype=np.float32))

    def _evaluate(self, Xt: torch.Tensor, yt: torch.Tensor, criterion) -> tuple[float, np.ndarray]:
        """Perte moyenne et prédictions sur un ensemble, en mode évaluation."""
        self.model_.eval()
        losses, preds = [], []
        with torch.no_grad():
            for i in range(0, len(Xt), 1024):
                logits = self.model_(Xt[i:i + 1024])
                losses.append(criterion(logits, yt[i:i + 1024]).item() * len(logits))
                preds.append(logits.argmax(1).numpy())
        return sum(losses) / len(Xt), np.concatenate(preds)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNNClassifier":
        torch.manual_seed(self.seed)  # même initialisation, quel que soit l'ordre des plis
        hp = self.hp
        self.val_group_ = pick_validation_group(self.groups, self.val_seed)
        is_val = self.groups == self.val_group_
        X_tr, y_tr, X_va, y_va = X[~is_val], y[~is_val], X[is_val], y[is_val]

        # z-score par canal, statistiques de la partie apprentissage du pli SEULEMENT
        # (sur toutes les fenêtres et tous les pas de temps), appliquées ensuite à la
        # validation et au test.
        self.mean_ = X_tr.mean(axis=(0, 1), keepdims=True)
        self.std_ = X_tr.std(axis=(0, 1), keepdims=True)
        self.std_[self.std_ == 0] = 1.0

        # Poids des classes = n / (k × n_c), comme class_weight="balanced" de scikit-learn
        counts = np.bincount(y_tr, minlength=self.n_classes).clip(min=1)
        weights = len(y_tr) / (self.n_classes * counts)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

        augment = self.flip_groups is not None
        if augment:
            # Augmentation par inversion d'axes, PENDANT L'ENTRAÎNEMENT SEULEMENT (jamais sur la
            # validation ni sur le test). Pour chaque fenêtre de chaque lot, chaque axe de chaque
            # capteur change de signe avec la probabilité flip_p ; l'accélération et la vitesse
            # angulaire de cet axe sont inversées ensemble. Même règle pour tous les capteurs et
            # tous les sujets : on ne cible ni S4 ni les chaussures.
            # But : rendre le réseau robuste aux conventions d'axes et au montage des capteurs
            # (un capteur monté autrement change le signe de certains axes, comme Body_Az des
            # chaussures de S4).
            # Limite : inverser un seul axe est une réflexion, pas une rotation physique (une
            # rotation de 180° inverse toujours deux axes à la fois, et une vraie réflexion
            # du repère inverserait aussi les deux autres axes de la vitesse angulaire, qui
            # est un pseudo-vecteur). Une partie des fenêtres augmentées ne correspond donc à
            # aucun montage réel.
            # L'inversion porte sur le signal brut, AVANT le z-score (statistiques de
            # l'apprentissage non augmenté), parce que la moyenne contient la gravité.
            Xt_tr = torch.from_numpy(np.ascontiguousarray(X_tr.transpose(0, 2, 1),
                                                          dtype=np.float32))
            mean_t = torch.from_numpy(self.mean_.transpose(0, 2, 1).astype(np.float32))
            std_t = torch.from_numpy(self.std_.transpose(0, 2, 1).astype(np.float32))
            chan_group = torch.from_numpy(np.asarray(self.flip_groups))
            n_groups = int(chan_group.max()) + 1
            flip_gen = torch.Generator().manual_seed(self.seed)  # générateur dédié, graine 42
        else:
            Xt_tr = self._to_tensor(X_tr)
        yt_tr = torch.from_numpy(y_tr.astype(np.int64))
        Xt_va, yt_va = self._to_tensor(X_va), torch.from_numpy(y_va.astype(np.int64))
        loader = DataLoader(TensorDataset(Xt_tr, yt_tr), batch_size=hp["batch_size"],
                            shuffle=True, generator=torch.Generator().manual_seed(self.seed))

        self.model_ = CNN1D(X.shape[2], self.n_classes, hp["dropout"])
        opt = torch.optim.Adam(self.model_.parameters(), lr=hp["lr"],
                               weight_decay=hp["weight_decay"])

        best_f1, best_state, wait = -np.inf, None, 0
        self.history_ = []
        for epoch in range(1, hp["max_epochs"] + 1):
            self.model_.train()
            total = 0.0
            for xb, yb in loader:
                if augment:
                    flip = torch.rand(len(xb), n_groups, generator=flip_gen) < self.flip_p
                    sign = 1.0 - 2.0 * flip[:, chan_group].float()  # (lot, canaux)
                    xb = (xb * sign.unsqueeze(-1) - mean_t) / std_t
                opt.zero_grad()
                loss = criterion(self.model_(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            # Perte d'entraînement : moyenne des lots pendant l'époque (mode train, avec dropout)
            val_loss, val_pred = self._evaluate(Xt_va, yt_va, criterion)
            val_f1 = fold_metrics(y_va, val_pred, self.n_classes)[0]["f1_macro"]
            self.history_.append({"epoch": epoch, "train_loss": total / len(Xt_tr),
                                  "val_loss": val_loss, "val_f1_macro": val_f1})
            if val_f1 > best_f1:  # amélioration stricte : à égalité, on garde la plus tôt
                best_f1, best_state, wait = val_f1, copy.deepcopy(self.model_.state_dict()), 0
                self.best_epoch_ = epoch
            else:
                wait += 1
                if wait >= hp["patience"]:
                    break
        self.model_.load_state_dict(best_state)  # restauration des meilleurs poids
        self.model_.eval()
        self.best_val_f1_ = float(best_f1)
        self.n_epochs_ = len(self.history_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xt = self._to_tensor(X)
        self.model_.eval()
        with torch.no_grad():
            return np.concatenate([self.model_(Xt[i:i + 1024]).argmax(1).numpy()
                                   for i in range(0, len(Xt), 1024)])

    def __getstate__(self):
        # Le pickle (taille du modèle dans run_protocol) garde ce qui sert à prédire :
        # poids, statistiques de normalisation, hyperparamètres. Pas les groupes ni l'historique.
        state = self.__dict__.copy()
        state.pop("groups", None)
        state.pop("history_", None)
        return state


def make_factory(subject: np.ndarray, session: np.ndarray, n_classes: int,
                 flip: np.ndarray | None = None, seed: int = SEED):
    """Fabrique pour run_protocol : groupes = séances (sujet-séance) des fenêtres d'entraînement.
    flip : groupes d'axes (flip_groups) pour activer l'augmentation, sinon None.
    seed : graine de l'entraînement (la séance de validation reste tirée avec 42)."""
    group = np.char.add(np.char.add(subject.astype(str), "-"), session.astype(str))
    return lambda fold: CNNClassifier(group[fold.train_idx], n_classes=n_classes,
                                      flip_groups=flip, seed=seed)


def plot_learning_curves(hist: pd.DataFrame, best_epoch: int, title: str, out: Path) -> None:
    """Pertes d'entraînement et de validation, F1 macro de validation, époque retenue."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(hist["epoch"], hist["train_loss"], "o-", ms=3, label="Entraînement")
    ax1.plot(hist["epoch"], hist["val_loss"], "s-", ms=3, label="Validation")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Entropie croisée pondérée")
    ax1.set_title("Pertes")
    ax2.plot(hist["epoch"], hist["val_f1_macro"], "s-", ms=3, color="tab:green",
             label="F1 macro (validation)")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("F1 macro")
    ax2.set_title("F1 macro de validation")
    for ax in (ax1, ax2):
        ax.axvline(best_epoch, color="black", ls="--", lw=1,
                   label=f"Époque retenue ({best_epoch})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load(path: Path):
    d = np.load(path)
    return (d["X"].astype(np.float32), d["y"], d["subject"], d["session"],
            [str(c) for c in d["class_names"]])


def load_channel_names(path: Path) -> list[str]:
    return [str(c) for c in np.load(path)["channel_names"]]


def time_one_fold(X, y, subject, session, classes, flip=None, seed: int = SEED) -> None:
    """Chronomètre le pli S1 de (b) et extrapole la durée des deux protocoles.

    Estimation : temps par (fenêtre d'entraînement × époque) mesuré sur ce pli, multiplié par
    le nombre total de fenêtres d'entraînement de chaque pli. Borne haute : 50 époques partout.
    """
    folds = {p: list(protocol_splits(p, subject, session)) for p in ("a", "b")}
    fold = folds["b"][0]
    clf = make_factory(subject, session, len(classes), flip, seed)(fold)
    t0 = time.perf_counter()
    clf.fit(X[fold.train_idx], y[fold.train_idx])
    dt = time.perf_counter() - t0
    n_fit = int((clf.groups != clf.val_group_).sum())
    per_win_epoch = dt / (n_fit * clf.n_epochs_)
    print(f"Pli {fold.name} de (b) : {dt:.1f} s, {clf.n_epochs_} époques "
          f"(meilleure : {clf.best_epoch_}), {n_fit} fenêtres d'apprentissage, "
          f"validation {clf.val_group_} ; {per_win_epoch * 1e3:.3f} ms par fenêtre et par époque")
    for p in ("a", "b"):
        n = sum(len(f.train_idx) for f in folds[p])
        print(f"  protocole ({p}) : {len(folds[p])} plis, {n} fenêtres d'entraînement au total ; "
              f"estimation avec {clf.n_epochs_} époques : {n * clf.n_epochs_ * per_win_epoch / 60:.1f} min, "
              f"borne haute (50 époques) : {n * 50 * per_win_epoch / 60:.1f} min")


def main() -> None:
    p = argparse.ArgumentParser(description="Approche profonde : 1D-CNN, protocoles a et b")
    p.add_argument("--windows", type=Path, default=Path("data/processed/windows_2s_50.npz"))
    p.add_argument("--time-one-fold", action="store_true",
                   help="chronomètre un pli de (b) et estime la durée totale, sans rien écrire")
    p.add_argument("--augment", action="store_true",
                   help=f"inversions d'axes aléatoires à l'entraînement (p = {FLIP_P}), "
                        "modèle « cnn_aug »")
    p.add_argument("--seed", type=int, default=SEED,
                   help="graine de l'entraînement (initialisation, lots, inversions) ; la séance "
                        "de validation reste tirée avec 42")
    p.add_argument("--protocols", default="a,b", help="protocoles à lancer, ex. « b » ou « a,b »")
    p.add_argument("--out-dir", type=Path, default=METRICS_DIR.parent,
                   help="répertoire de sortie (metrics/ et figures/) ; autre que results/ pour "
                        "ne rien écraser")
    a = p.parse_args()
    protocols = [s.strip() for s in a.protocols.split(",") if s.strip()]
    metrics_dir, fig_dir = a.out_dir / "metrics", a.out_dir / "figures"
    set_seed(a.seed)
    make_deterministic()

    X, y, subject, session, classes = load(a.windows)
    m = CNN1D(X.shape[2], len(classes))
    print(f"{X.shape[0]} fenêtres {X.shape[1:]} -> entrée (n, {X.shape[2]}, {X.shape[1]}), "
          f"classes {classes}")
    print(f"CNN1D : {n_parameters(m)} paramètres entraînables, state_dict {state_dict_bytes(m)} "
          f"octets ; PyTorch {torch.__version__}, {torch.get_num_threads()} fils")
    name = "cnn_aug" if a.augment else "cnn"
    flip = flip_groups(load_channel_names(a.windows)) if a.augment else None
    if a.augment:
        print(f"Modèle « {name} » : chaque axe-capteur ({flip.max() + 1} groupes) inversé "
              f"avec p = {FLIP_P} à l'entraînement")
    if a.time_one_fold:
        time_one_fold(X, y, subject, session, classes, flip, a.seed)
        return

    print(f"Graine {a.seed}, protocoles {protocols}, sorties dans {a.out_dir}")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    summaries = []
    for protocol in protocols:
        histories = []

        def on_fold_end(fold, model, protocol=protocol, histories=histories):
            h = pd.DataFrame(model.history_)
            histories.append(h.assign(fold=fold.name))
            if fold.name == CURVE_FOLDS[protocol]:
                plot_learning_curves(
                    h, model.best_epoch_,
                    f"1D-CNN{' avec inversions d’axes' if a.augment else ''}, protocole "
                    f"({protocol}), pli de test {fold.name} "
                    f"(validation interne : {model.val_group_})",
                    fig_dir / f"learning_curves_{name}_{protocol}.png")
            return {"val_group": model.val_group_, "best_epoch": model.best_epoch_,
                    "n_epochs": model.n_epochs_, "best_val_f1_macro": model.best_val_f1_,
                    "n_params": n_parameters(model.model_),
                    "state_dict_bytes": state_dict_bytes(model.model_)}

        print(f"\nÉvaluation : {name}, protocole ({protocol})")
        summaries.append(run_protocol(protocol, name,
                                      make_factory(subject, session, len(classes), flip, a.seed),
                                      X, y, subject, session, classes, on_fold_end=on_fold_end,
                                      metrics_dir=metrics_dir, fig_dir=fig_dir))
        pd.concat(histories)[["fold", "epoch", "train_loss", "val_loss", "val_f1_macro"]].to_csv(
            metrics_dir / f"{name}_{protocol}_history.csv", index=False, float_format="%.6g")
    total_min = (time.perf_counter() - t_start) / 60

    (metrics_dir / f"{name}_hyperparameters.json").write_text(
        json.dumps({**HPARAMS, "seed": a.seed, "validation_seed": SEED, "protocols": protocols,
                    "n_params": n_parameters(m),
                    **({"augment": "inversion d'axes", "flip_p": FLIP_P} if a.augment else {}),
                    "torch": torch.__version__, "threads": torch.get_num_threads(),
                    "total_minutes": round(total_min, 1)}, indent=2), encoding="utf-8")

    # Tableau de synthèse : on part de results_summary.csv du répertoire de sortie (ou, au
    # premier lancement, de classic_summary.csv de référence, en lecture seule) et on remplace
    # seulement les lignes du modèle et des protocoles lancés.
    base = metrics_dir / "results_summary.csv"
    prev = pd.read_csv(base if base.exists() else METRICS_DIR / "classic_summary.csv")
    drop = (prev["model"] == name) & prev["protocol"].isin(protocols)
    table = pd.concat([prev[~drop],
                       pd.DataFrame([summary_row(s) for s in summaries])], ignore_index=True)
    order = ["dummy", "rf", "svm", "cnn", "cnn_aug"]
    table["_rank"] = table["model"].map({m: i for i, m in enumerate(order)}).fillna(len(order))
    table = (table.sort_values(["_rank", "protocol"], kind="stable")
             .drop(columns="_rank").reset_index(drop=True))
    table.to_csv(metrics_dir / "results_summary.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print("\n" + table[["model", "protocol", "accuracy_mean", "accuracy_std", "f1_macro_mean",
                        "f1_macro_std", "f1_Lie_mean", "pooled_f1_macro", "pooled_f1_Lie",
                        "train_time_s_mean", "model_size_bytes_mean"]].round(4).to_string())
    print(f"\nDurée totale : {total_min:.1f} min")


if __name__ == "__main__":
    main()
