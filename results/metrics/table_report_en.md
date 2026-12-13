| Model | Prot. | Accuracy | Macro F1 (mean ± SD) | Weighted F1 (mean ± SD) | Pooled macro F1 | Lie F1 | Training (s) | Size | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Majority class | (a) | 0.470 | 0.169 ± 0.042 | 0.307 ± 0.115 | 0.166 | 0.000 | 0.0 | 486 B | — |
| Majority class | (b) | 0.496 | 0.165 ± 0.013 | 0.330 ± 0.065 | 0.166 | 0.000 | 0.0 | 486 B | — |
| RF | (a) | 0.943 | 0.930 ± 0.083 | 0.941 ± 0.052 | 0.945 | 0.991 | 4.0 | 6.6 MB | — |
| RF | (b) | 0.916 | 0.886 ± 0.108 | 0.912 ± 0.030 | 0.887 | 0.804 | 22.5 | 17.7 MB | 47.32 |
| SVM | (a) | 0.952 | 0.948 ± 0.055 | 0.952 ± 0.041 | 0.955 | 0.993 | 1.2 | 4.9 MB | — |
| SVM | (b) | 0.910 | 0.867 ± 0.137 | 0.905 ± 0.034 | 0.878 | 0.751 | 16.2 | 16.5 MB | 25.47 |
| 1D-CNN | (a) | 0.938 | 0.925 ± 0.080 | 0.936 ± 0.053 | 0.933 | 0.964 | 23.1 | 434 kB | — |
| 1D-CNN | (b) | 0.710 | 0.680 ± 0.286 | 0.716 ± 0.241 | 0.654 | 0.622 | 118.3 | 434 kB | 0.67 |
| 1D-CNN + axis flips | (a) | 0.939 | 0.940 ± 0.050 | 0.939 ± 0.046 | 0.944 | 0.991 | 29.7 | 434 kB | — |
| 1D-CNN + axis flips | (b) | 0.903 | 0.918 ± 0.053 | 0.901 ± 0.067 | 0.917 | 0.989 | 104.9 | 434 kB | 0.71 |

Means over folds: 24 in (a), 4 in (b). Weighted F1: per-class F1 weighted by the true
support of each class in the test fold. Lie F1: mean over the folds where the class is
defined (20 folds in (a): the Drill sessions contain no Lie). Pooled macro F1: computed
from the confusion matrix accumulated over all folds. Training: final fit per fold,
excluding hyperparameter tuning (RF, SVM), on 8 cores (RF: all cores; SVM: 1 thread;
CNN: 4 PyTorch threads). Size: pickled model. Latency: one raw window (2 s, 42 channels)
to predicted class, feature extraction included for RF and SVM, 1 thread, median of 5
repetitions over 300 windows; measured on the models of fold S1 of protocol (b) only
(python -m src.timing).
