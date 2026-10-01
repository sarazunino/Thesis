# ResNet152

ResNet-152 è una rete neurale convoluzionale profonda utilizzata principalmente per la visione artificiale e il riconoscimento delle immagini.

## Overview

Confrontare tre strategie di etichettatura della sensibilità delle immagini

- **gender-agnostic**: media grezza di tutti i giudizi
- **gender-debiased**: i due generi di annotatori pesano 50/50
  nell'aggregazione, indipendentemente da quanti annotatori ci sono per
  ciascun genere.
- **female-biased**: il gruppo F ha un peso maggiore sulla media finale

Le tre strategie usano l'intersezione delle immagini valide in tutte e tre le etichettature.

| Strategia | Positivi | % |
|---|---|---|
| agnostic | 1266 | 22,5% |
| debiased | 1053 | 18,7% |
| female biased | 963 | 17,1% |
 
Sulle stesse foto il numero di "Sensibile" diminuisce al crescere del peso del gruppo F.

**il metodo di etichettatura cambia il comportamento di un classificatore addestrato su quei dati?**

## Risultati

**Confusion matrix: agnostic**
```
          pred 0   pred 1
true 0      408.3    41.7
true 1       22      89
```

**Confusion matrix: debiased**:
```
          pred 0   pred 1
true 0      423.7    41.3
true 1      19.3     76.7
```

**Confusion matrix: female-biased**:
```
          pred 0   pred 1
true 0      430      38
true 1      23.7     69
```

Ogni modello è valutato sul test set con la propria label. Media ± deviazione standard su 3 seed (42, 43, 44).

| Metrica | Agnostic | Debiased | Female biased |
|---|---|---|---|
| Accuracy | 0.887 ± 0.010 | 0.892 ± 0.003 | 0.890 ± 0.007 |
| F1 (classe sensibile) | 0.737 ± 0.013 | 0.716 ± 0.015 | 0.692 ± 0.013 |
| Recall (classe sensibile) | 0.802 ± 0.016 | 0.799 ± 0.078 | 0.746 ± 0.006 |
| Precision (classe sensibile) | 0.683 ± 0.032 | 0.652 ± 0.029 | 0.647 ± 0.026 |

**F1 incrociata**

| Modello | eval agnostic | eval debiased | eval female biased |
|---|---|---|---|
| agnostic | 0.737 ± 0.013 | 0.692 ± 0.029 | 0.686 ± 0.033 |
| debiased | 0.703 ± 0.024 | 0.716 ± 0.015 | 0.707 ± 0.014 |
| female biased | 0.672 ± 0.020 | 0.695 ± 0.011 | 0.692 ± 0.013 |

**Recall e precision incrociate**

| Recall | eval agnostic | eval debiased | eval female biased |
|---|---|---|---|
| agnostic | 0,802 ± 0,016 | 0,816 ± 0,006 | 0,824 ± 0,012 |
| debiased | 0,727 ± 0,077 | 0,799 ± 0,078 | 0,803 ± 0,076 |
| female biased | 0,661 ± 0,005 | 0,736 ± 0,006 | 0,746 ± 0,006 |
 
| Precision | eval agnostic | eval debiased | eval female biased |
|---|---|---|---|
| agnostic | 0,683 ± 0,032 | 0,601 ± 0,042 | 0,589 ± 0,043 |
| debiased | 0,686 ± 0,025 | 0,652 ± 0,029 | 0,635 ± 0,030 |
| female biased | 0,684 ± 0,036 | 0,659 ± 0,024 | 0,647 ± 0,026 |

**Immagini su cui le label divergono**
 
Nel test set solo 22 immagini su 561 hanno label diverse tra strategie.
 
| Pattern (A=agnostic, D=debiased, F=female biased) | Immagini |
|---|---|
| A1 D0 F0 | 15 |
| A1 D1 F0 | 5 |
| A0 D0 F1 | 2 |
 
Numero di predizioni "Sensibile" per modello su queste immagini:
 
| Pattern | agnostic | debiased | female biased |
|---|---|---|---|
| A1 D0 F0 (15 immagini) | 0,71 | 0,27 | 0,18 |
| A1 D1 F0 (5 immagini) | 0,53 | 0,53 | 0,47 |
| A0 D0 F1 (2 immagini) | 0,50 | 0,33 | 0,50 |
 
Sulle 15 immagini `A1 D0 F0` i modelli debiased e female biased predicono "Sensibile" molto meno dell'agnostic (27% e 18% contro 71%). L'etichettatura cambia ciò che il modello impara. 

## Interpretazione/Conclusione

L'effetto sulle etichette è reale e direzionale. Le tre etichettature producono label diverse solo su una quota ridotta di immagini e le differenze di F1 tra i modelli sono modeste e confrontabili con la variabilità tra seed. L'effetto più evidente riguarda le immagini su cui le label divergono, i modelli debiased e female biased predicono "Sensibile" molto meno dell'agnostic, segno che il modello assorbe lo spostamento delle etichette. 