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

## Reproduire les résultats

Lancer les commandes dans cet ordre, depuis la racine du projet (graine 42 partout). Durées
mesurées sur un portable Windows à 8 cœurs, sur CPU :

| # | Commande | Produit | Durée |
|---|---|---|---|
| 1 | `python -m src.download` | `data/raw/` (zip de 307 Mo) | selon la connexion (non mesurée) |
| 2 | `python -m src.data` | `data/processed/windows_2s_50.npz` | ~35 s |
| 3 | `python -m src.explore` | figures et `data_summary.csv` | ~35 s |
| 4 | `python -m src.features` | `data/processed/features_2s_50.npz` (763 caractéristiques) | ~30 s |
| 5 | `python -m src.classic` | métriques, matrices de confusion, importances RF | ~64 min |
| 6 | `python -m src.deep` | 1D-CNN : métriques, matrices de confusion, courbes d'apprentissage, `results_summary.csv` | ~17 min |
| 7 | `python -m src.orientation` | diagnostic de l'orientation des capteurs par sujet (`orientation_by_subject.csv` / `.png`) | ~18 s |
| 8 | `python -m src.deep --augment` | 1D-CNN avec inversions d'axes aléatoires (`cnn_aug_*`), ajouté à `results_summary.csv` | ~19 min |

L'étape 5 passe la plus grande partie de son temps à régler les hyperparamètres (environ
15 min pour la random forest et 42 min pour le SVM). L'étape 6 entraîne le 1D-CNN (PyTorch,
CPU, hyperparamètres fixés sans grille) sur les 28 plis ; elle lit `classic_summary.csv`,
donc elle vient après l'étape 5. `python -m src.deep --time-one-fold` chronomètre un seul pli
(environ 75 s). L'étape 8 réentraîne le même CNN en inversant au hasard le signe de chaque
axe de chaque capteur (p = 0,2, entraînement seulement) pour le rendre robuste au montage des
capteurs ; elle complète `results_summary.csv` sans toucher aux autres lignes. Les résultats
sont écrits dans `results/metrics/` et `results/figures/`.

## Reproduction rapide

Versions exactes de l'environnement de référence (Python 3.12.5) : `requirements-lock.txt`
(produit par `pip freeze`). La roue `torch==2.15.0+cpu` vient de l'index PyTorch CPU :

```powershell
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Le mode `--fast` de `src.classic` saute le réglage des hyperparamètres et réutilise ceux de
`results/metrics/classic_hyperparameters.json` (versionné). Il reproduit à l'identique
`classic_summary.csv`, les fichiers par pli, les matrices de confusion et les importances de
la RF ; seuls les temps diffèrent (vérifié). Ordre des commandes et durées mesurées (portable
Windows à 8 cœurs, CPU) :

| # | Commande | Durée mesurée |
|---|---|---|
| 1 | `python -m src.download` | selon la connexion (non mesurée) |
| 2 | `python -m src.data` | ~35 s |
| 3 | `python -m src.explore` | ~35 s |
| 4 | `python -m src.features` | ~30 s |
| 5 | `python -m src.classic --fast` | 5,6 min |
| 6 | `python -m src.deep` | ~17 min |
| 7 | `python -m src.orientation` | ~18 s |
| 8 | `python -m src.deep --augment` | ~19 min |
| 9 | `python -m src.timing` | 10,8 min (réentraîne 4 modèles sur 1 fil, puis mesure) |
| 10 | `python -m src.report` | ~8 s |
| 11 | `python -m src.diagram` | ~5 s |
| 12 | `python -m src.deep [--augment] --seed k --protocols b --out-dir results/seeds/seed_k`, pour k = 0, 1, 2 et avec / sans `--augment` | 34 min pour les 6 lancements |
| 13 | `python -m src.seeds` | ~4 s |

Total sans le téléchargement et sans les étapes 12–13 : environ 55 min (contre environ
113 min avec le réglage complet de l'étape 5). Les étapes 12–13 mesurent la variabilité du
CNN selon la graine (protocole (b)), sans toucher aux résultats de référence (graine 42). `python -m src.timing --plot-only` redessine `timing.png` à partir de
`timing.csv` sans refaire les mesures.

Limite connue : les résultats du CNN sont déterministes pour un nombre de fils PyTorch donné
(4 ici, valeur par défaut sur cette machine), mais pas d'une configuration à l'autre. Avec
1 fil, le pli S1 du protocole (b) donne un F1 macro de 0,795 au lieu de 0,866 (voir
`results/metrics/timing.csv`). Les sommes en virgule flottante ne sont pas faites dans le
même ordre, et l'entraînement amplifie ces écarts. La RF et le SVM ne sont pas concernés.

Les figures du rapport sont dans `results/figures/report/` : PNG 300 dpi et PDF, en anglais
avec le point décimal, police de 8 pt. Elles font la largeur d'une colonne IEEE ; le schéma
`system_overview` fait la largeur d'une double colonne (18 cm). Les tableaux
`results/metrics/table_report.md` (français) et `table_report_en.md` (anglais) sont produits
par les étapes 10 et 11, à partir des résultats déjà sauvegardés.

## Structure

```
data/raw/           données brutes Opportunity (non versionnées)
data/processed/     données prétraitées (non versionnées)
src/                code source (utils.py : set_seed, etc.)
notebooks/          exploration et analyses
results/figures/    figures générées (report/ : figures au format du rapport)
results/metrics/    métriques (CSV / JSON)
report/             rapport final
```
