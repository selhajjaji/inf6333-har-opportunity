# Reconnaissance des modes de locomotion à partir de capteurs inertiels portés

Projet de session INF 6333 (Éléments d'intelligence artificielle appliquée), UQO, automne 2026.
Professeure : A.-M. Cretu. Étudiante : Sabra EL Hajjaji.

## Objectif

Reconnaître le mode de locomotion (debout, marche, assis, couché) à partir des centrales
inertielles portées du jeu de données **Opportunity** (UCI id 226, CC BY 4.0), en comparant deux
approches :

1. **Classique** : caractéristiques conçues à la main + SVM multiclasse et random forest ;
2. **Profonde** : 1D-CNN, puis DeepConvLSTM, appris directement sur les fenêtres de signaux.

Les deux approches sont évaluées par l'exactitude, le F1 macro, des matrices de confusion et les temps
d'entraînement et d'inférence, selon deux protocoles : modèles par sujet, et un sujet entier laissé hors
de l'entraînement.

## Installation (Windows, Python 3.10 à 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch est installé en version CPU (index `download.pytorch.org/whl/cpu` déclaré dans
`requirements.txt`).

Les scripts se lancent depuis la racine du projet : `python -m src.<module>`.

## Utilisation

```powershell
python -m src.download   # télécharge et décompresse Opportunity dans data/raw/ (~292 Mo)
python -m src.data       # prétraitement -> data/processed/windows_2s_50.npz
python -m src.explore    # figures (results/figures/) et data_summary.csv (results/metrics/)
```

Options du prétraitement : `python -m src.data --help` (longueur de fenêtre, chevauchement,
fréquence de coupure, ondelettes, etc.).

## Structure

```
data/raw/           données brutes Opportunity (non versionnées)
data/processed/     données prétraitées (non versionnées)
src/                code source (utils.py : set_seed, etc.)
notebooks/          exploration et analyses
results/figures/    figures générées
results/metrics/    métriques (CSV / JSON)
report/             rapport final
```
