# Risultati: effetto della strategia di aggregazione sul modello

## Setup in breve

- Modello: ResNet50 pre-addestrata su ImageNet, 1 logit di output, BCE con target soft (0.5 per i pareggi).
- Tre strategie di aggregazione (`agnostic`, `debiased`, `female_biased`) sulle stesse immagini e con gli stessi iperparametri: cambiano solo le label.
- Immagini in pareggio mantenute con label 0.5: 324 in `agnostic`, 146 in `debiased`, 115 in `female_biased`; quasi disgiunte tra strategie (solo 2 in tutte e tre).
- Metrica principale: AUC sulle sole immagini con label definita. Soglia scelta sul validation (massimo F1).

## Risultati aggregati (media e std sui seed)

| Strategia | AUC | AP | F1 | Recall | amb_dev | AUC vs label agnostic | % predetti positivi (soglia 0.5) |
|---|---|---|---|---|---|---|---|
| agnostic | 0.930 ± 0.003 | 0.814 ± 0.008 | 0.717 | 0.771 | 0.271 | 0.930 | 25.6% |
| debiased | 0.906 ± 0.000 | 0.699 ± 0.010 | 0.632 | 0.770 | 0.266 | 0.918 | 18.8% |
| female_biased | 0.889 ± 0.004 | 0.648 ± 0.023 | 0.595 | 0.631 | 0.291 | 0.881 | 17.4% |

Lettura:
- Le prestazioni calano al crescere del peso delle annotatrici, con differenze tra strategie (0.02-0.04 di AUC) molto maggiori della variabilità tra seed (0.003-0.004).
- La quota di immagini predette come sensibili segue la prevalenza dei positivi nel train (1198, 965, 836): il modello assorbe lo spostamento verso "non sensibile" presente nelle label.
- L'AP dipende dalla prevalenza dei positivi, che cambia tra strategie: il suo calo non va letto tutto come perdita di qualità.

## Gruppi di immagini nel test (622)

| Gruppo | Definizione | n |
|---|---|---|
| stabili | stessa label in tutte le strategie | 539 |
| agnostic ambigua | pareggio in `agnostic` | 34 |
| ag=1 → fb=0 | sensibile in `agnostic`, non sensibile in `female_biased` | 26 |
| altre contese | differisce solo `debiased` (o altri casi) | 14 |
| ag=0 → fb=1 | non sensibile in `agnostic`, sensibile in `female_biased` | 9 |

### Probabilità media predetta

| Gruppo | agnostic | debiased | female_biased |
|---|---|---|---|
| ag=0 → fb=1 | 0.419 | 0.358 | 0.475 |
| ag=1 → fb=0 | 0.664 | 0.414 | 0.345 |
| agnostic ambigua | 0.511 | 0.426 | 0.329 |
| altre contese | 0.767 | 0.542 | 0.341 |
| stabili | 0.224 | 0.187 | 0.179 |

### Spostamento p(female_biased) − p(agnostic), IC 95% (bootstrap)

| Gruppo | n | Media | IC 95% |
|---|---|---|---|
| ag=0 → fb=1 | 9 | +0.056 | [−0.028, 0.142] |
| ag=1 → fb=0 | 26 | −0.319 | [−0.408, −0.238] |
| agnostic ambigua | 34 | −0.181 | [−0.270, −0.097] |
| altre contese | 14 | −0.426 | [−0.553, −0.286] |
| stabili | 539 | −0.045 | [−0.059, −0.032] |

### AUC sulle immagini stabili (stesso test per tutti), IC 95%

| Strategia | AUC | IC 95% |
|---|---|---|
| agnostic | 0.934 | [0.907, 0.957] |
| debiased | 0.938 | [0.914, 0.960] |
| female_biased | 0.926 | [0.897, 0.949] |

## Interpretazione

Il modello è una sonda: mostra che l'aggregazione cambia ciò che viene appreso soprattutto dove annotatori e annotatrici divergono, lasciando quasi invariata la parte non controversa. Non spiega perché le annotatrici votino diversamente.