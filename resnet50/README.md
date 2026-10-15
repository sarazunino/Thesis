# Risultati: effetto della strategia di aggregazione sul modello

## Setup in breve

- Modello: ResNet50 pre-addestrata su ImageNet, 1 logit di output, BCE con target soft (0.5 per i pareggi).
- Tre strategie di aggregazione (`agnostic`, `debiased`, `female_biased`) sulle stesse immagini e con gli stessi iperparametri: cambiano solo le label.
- Immagini in pareggio mantenute con label 0.5: 324 in `agnostic`, 146 in `debiased`, 115 in `female_biased`; quasi disgiunte tra strategie (solo 2 in tutte e tre).
- Metrica principale: AUC sulle sole immagini con label definita. Soglia scelta sul validation (massimo F1).

## 1. Risultati aggregati (media e std sui seed)

| Strategia | AUC | AP | F1 | Recall | amb_dev | AUC vs label agnostic | % predetti positivi (soglia 0.5) |
|---|---|---|---|---|---|---|---|
| agnostic | 0.930 ± 0.003 | 0.814 ± 0.008 | 0.717 | 0.771 | 0.271 | 0.930 | 25.6% |
| debiased | 0.906 ± 0.000 | 0.699 ± 0.010 | 0.632 | 0.770 | 0.266 | 0.918 | 18.8% |
| female_biased | 0.889 ± 0.004 | 0.648 ± 0.023 | 0.595 | 0.631 | 0.291 | 0.881 | 17.4% |

Lettura:
- Le prestazioni calano al crescere del peso delle annotatrici, con differenze tra strategie (0.02-0.04 di AUC) molto maggiori della variabilità tra seed (0.003-0.004).
- La quota di immagini predette come sensibili segue la prevalenza dei positivi nel train (1198, 965, 836): il modello assorbe lo spostamento verso "non sensibile" presente nelle label.
- L'AP dipende dalla prevalenza dei positivi, che cambia tra strategie: il suo calo non va letto tutto come perdita di qualità.
- `amb_dev` (0.27, 0.27, 0.29) è simile tra strategie: con 13-34 ambigue nel test non è interpretabile come differenza.

## 2. Gruppi di immagini nel test (622)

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

## 3. Conclusioni principali

1. **Sulle immagini non controverse il modello non peggiora.** L'AUC sulle stabili è praticamente uguale nei tre modelli (intervalli sovrapposti). Il calo di AUC negli aggregati viene dalle immagini contese e ambigue (83 su 622, circa 13% del test), non da una perdita generale di capacità. Una differenza piccola non è comunque esclusa.
2. **Sulle immagini contese il modello segue le label di training.** Sulle 26 immagini ag=1 → fb=0 la probabilità media scende da 0.664 a 0.345 (−0.32, IC lontano da 0). `debiased` fa già gran parte del cammino.
3. **Asimmetria.** Nel test ci sono 26 immagini che passano da sensibile a non sensibile contro 9 nell'altra direzione, coerente con il fatto che le annotatrici assegnano meno la classe "sensibile". Sulle 9 ag=0 → fb=1 l'IC include 0 e con n=9 non si può concludere nulla.
4. **Effetto di calibrazione sulle stabili.** La probabilità media passa da 0.224 a 0.179 con AUC invariata: `female_biased` ordina le immagini altrettanto bene ma assegna probabilità più basse, perché ha visto meno positivi. Spiega il calo di F1 e recall a soglia fissa.
5. **Ambigue.** La media delle probabilità di `agnostic` sulle sue ambigue (0.511) è vicina a 0.5, ma `amb_dev` ≈ 0.27 indica che sulle singole immagini il modello è spesso sicuro: gli errori si compensano. Non è prova che il modello "riconosca l'incertezza".

## 4. Interpretazione

Il modello è una sonda: mostra che l'aggregazione cambia ciò che viene appreso soprattutto dove annotatori e annotatrici divergono, lasciando quasi invariata la parte non controversa. Non spiega perché le annotatrici votino diversamente.

## 5. Limiti

- Partizione unica; gruppi contesi nel test molto piccoli (9, 14, 26, 34), quindi intervalli larghi.
- Il bootstrap copre il campionamento delle immagini, non la variabilità tra seed; le probabilità per gruppo sono mediate sui seed. Con 2-3 seed la std è una stima grossolana.
- Iperparametri fissati a priori, identici per tutte le strategie, non ottimizzati.
- Selezione del modello e soglia sul validation con label proprie, che differiscono leggermente tra strategie.
- Manca il controllo negativo (genere assegnato a caso con gli stessi pesi), che separerebbe l'effetto del genere da un generico effetto del pesare diversamente.
- Il Brier per gruppo è calcolato sulle label proprie, quindi non è confrontabile tra colonne nei gruppi misti.
- Il recall di `female_biased` ha std 0.0000: verificare in `test_predictions.csv` che i seed producano predizioni diverse.
- La definizione esatta di `debiased` e `female_biased` va riportata nella tesi.

## 6. Possibili sviluppi

- Bootstrap appaiato della differenza di AUC sulle stabili (agnostic vs female_biased).
- Come vengono risolte nelle altre strategie le ambigue di `agnostic`.
- Analisi qualitativa di alcune immagini ag=1 → fb=0.
- Controllo negativo con genere casuale e/o cross-validation.