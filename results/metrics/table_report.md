| Modèle | Prot. | Exactitude | F1 macro (moy. ± é.-t.) | F1 pondéré (moy. ± é.-t.) | F1 macro pooled | F1 « Couché » | Entraînement (s) | Taille | Latence (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Classe majoritaire | (a) | 0,470 | 0,169 ± 0,042 | 0,307 ± 0,115 | 0,166 | 0,000 | 0,0 | 486 o | — |
| Classe majoritaire | (b) | 0,496 | 0,165 ± 0,013 | 0,330 ± 0,065 | 0,166 | 0,000 | 0,0 | 486 o | — |
| RF | (a) | 0,943 | 0,930 ± 0,083 | 0,941 ± 0,052 | 0,945 | 0,991 | 4,0 | 6,6 Mo | — |
| RF | (b) | 0,916 | 0,886 ± 0,108 | 0,912 ± 0,030 | 0,887 | 0,804 | 22,5 | 17,7 Mo | 47,32 |
| SVM | (a) | 0,952 | 0,948 ± 0,055 | 0,952 ± 0,041 | 0,955 | 0,993 | 1,2 | 4,9 Mo | — |
| SVM | (b) | 0,910 | 0,867 ± 0,137 | 0,905 ± 0,034 | 0,878 | 0,751 | 16,2 | 16,5 Mo | 25,47 |
| 1D-CNN | (a) | 0,938 | 0,925 ± 0,080 | 0,936 ± 0,053 | 0,933 | 0,964 | 23,1 | 434 ko | — |
| 1D-CNN | (b) | 0,710 | 0,680 ± 0,286 | 0,716 ± 0,241 | 0,654 | 0,622 | 118,3 | 434 ko | 0,67 |
| 1D-CNN + inversions | (a) | 0,939 | 0,940 ± 0,050 | 0,939 ± 0,046 | 0,944 | 0,991 | 29,7 | 434 ko | — |
| 1D-CNN + inversions | (b) | 0,903 | 0,918 ± 0,053 | 0,901 ± 0,067 | 0,917 | 0,989 | 104,9 | 434 ko | 0,71 |

Moyennes sur les plis : 24 en (a), 4 en (b). F1 pondéré : F1 par classe pondéré par le
support réel de chaque classe dans le pli de test. F1 « Couché » : moyenne sur les plis où
la classe est définie (20 plis en (a) : les séances Drill n'ont pas de « Couché »). F1 macro
pooled : calculé sur la matrice de confusion cumulée sur tous les plis. Entraînement :
ajustement final par pli, réglage des hyperparamètres non compté (RF, SVM), sur 8 cœurs
(RF : tous les cœurs ; SVM : 1 fil ; CNN : 4 fils PyTorch). Taille : pickle du modèle.
Latence : une fenêtre brute (2 s, 42 canaux) jusqu'à la classe prédite, caractéristiques
comprises pour RF et SVM, 1 fil, médiane de 5 répétitions sur 300 fenêtres ; mesurée sur
les modèles du pli S1 du protocole (b) seulement (python -m src.timing).
