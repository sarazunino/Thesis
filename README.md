# Analisi del Gender Bias nell'Annotazione e Classificazioni di Immagini

## Overview

Analisi le annotazioni effettuate da diversi annotatori su un dataset di immagini rispetto alla categoria *Sensibilità* per capire quanto gli annotatori sono d'accordo tra loro nel complesso e se l'accordo e la distribuzione delle etichette cambiano in base al genere dell'annotatore.
Creazione di diverse etichettature per il training dei modelli: *gender-agnostic* (ogni annotatore ha lo stesso peso, senza considerare il genere) *gender-debiased* (bilancia il peso dei due gruppi di genere al 50% per entrambi) e *female biased* (assegna una maggiore importanza alle annotazioni del gruppo femminile).

## Dataset

Il dataset contiene:

- **53.545 annotazioni totali**
- **9 annotatori**
- **6.220 immagini**

Il genere degli annotatori non è presente nei dati originali, è stato ricostruito manualmente a partire dall'indirizzo email tramite una mappatura esterna. 

## Process

### Statistiche descrittive e accordo, tutti gli annotatori insieme

- **Numero di annotazioni per annotatore** il contributo è parzialmente uniforme (media ≈5949, min 3785, max 6220 annotazioni). 8 annotatori hanno valutato tutte le 6.220 immagini e 1 solo una parte del dataset.
- **Numero di annotatori per immagine**: varia da 8 a 9, con media ≈8,6.
- **Distribuzione delle etichette**: *Non sensibile* 71,36% (38.210), *Sensibile* 27,71% (14.837), *Non so* 0,93% (498). Dataset sbilanciato verso la classe non sensibile. La distribuzione varia molto da annotatore ad annotatore (es. da ~3% a ~39% di "Sensibile").
- **Accordo per immagine**: media ≈0,82, mediana ≈0,88; il 40,0% delle immagini ha accordo massimo (1,0).
- **Cohen's kappa a coppie**:  
   - Kappa medio (non pesato): **0,340**
   - Kappa mediano: **0,298**
   - Kappa medio pesato: **0,365**
L'accordo si colloca in **scarso/moderato**, la maggior parte delle coppie si concentra nella fascia scarso–moderato, con solo un piccolo gruppo di coppie molto allineate (~0,85–0,90).

### Statistiche descrittive e accordo, intra-genere

- **Volume di annotazioni per genere**: M = 34.885, F = 18.660 (riflette il diverso numero di annotatori nei due gruppi); il gruppo M presenta più variabilità (std ≈994) per la presenza di un annotatore con un numero ridotto di annotazioni.
- **Distribuzione delle etichette per genere**:
   - F: Non sensibile 81,17%, Sensibile 17,95%, Non so 0,88%
   - M: Non sensibile 66,11%, Sensibile 32,93%, Non so 0,96%
   - Gli annotatori M assegnano "Sensibile" quasi il doppio delle volte rispetto alle annotatrici F.
- **Variabilità individuale per genere** (percentuale di "Sensibile" per annotatore): mediana F = 20,69% (3 annotatrici), mediana M = 36,06% (6 annotatori); variabilità interna maggiore nel gruppo M (std ≈13,76 vs ≈6,17).
- **Immagini con massimo disaccordo tra generi**: 55 immagini (0,88% del totale) mostrano una differenza del 100% tra la quota di annotatori M e F che le classificano come "Sensibile".
- **Accordo Cohen's kappa per tipo di coppia** (kappa applicata a coppie classificate come M-M, F-F, M-F):
   - F-F: kappa medio 0,474 (3 coppie)
   - M-M: kappa medio 0,386 (15 coppie)
   - M-F: kappa medio 0,279 (18 coppie)
   - Le coppie dello stesso genere sono più concordi delle coppie miste.
- **Accordo percentuale grezzo** (senza correzione per il caso): F-F 0,84, M-M 0,76, M-F 0,72, risultato coerente con il kappa.
- **Kappa intra-genere** (kappa a coppie calcolato separatamente entro ciascun gruppo): F kappa medio 0,474 (mediano 0,481, pesato 0,474); M kappa medio 0,386 (mediano 0,301, pesato 0,437). Il gruppo M mostra più variabilità interna (una coppia quasi perfettamente allineata e un annotatore molto disallineato), il gruppo F è più uniforme ma meno rappresentativo.

### Conclusioni

Il dataset (53.545 annotazioni su 6.220 immagini, 9 annotatori) è dominato dalla classe "Non sensibile" (~71%), mentre "Sensibile" costituisce ~27%. Nonostante un'ampia quota di immagini con consenso elevato (~40% con accordo massimo), l'accordo inter-annotatore a coppie è solo scarso/moderato (kappa medio ≈0,34, mediano ≈0,30). L'analisi intra-genere mostra che le coppie dello stesso genere sono mediamente più concordi delle coppie miste, e che gli annotatori di genere M etichettano "Sensibile" con frequenza maggiore rispetto alle annotatrici F, un pattern coerente sia nel Cohen's kappa sia nell'accordo percentuale grezzo.

## Costruzione delle etichette gender-agnostic / gender-debiased / female-biased

**Definizione scelta per le ipotesi di etichettatura**:

- **gender-agnostic**: per ogni immagine, l'etichetta è quella con il maggior numero di voti considerando tutti gli annotatori insieme, senza distinzione di genere (maggioranza assoluta).
- **gender-debiased**: per ogni immagine si calcola prima la distribuzione delle etichette *separatamente* nel gruppo M e nel gruppo F, poi si fa la media delle due distribuzioni dando peso uguale ai due gruppi (indipendentemente dal numero di annotatori in ciascuno) e si prende l'etichetta con lo score medio più alto. In questo modo il gruppo M (più numeroso) non "pesa" più del gruppo F nella determinazione dell'etichetta finale.
- **female-biased**: come per il gender-debiased, si calcola la distribuzione delle etichette separatamente nel gruppo M e nel gruppo F, ma le due distribuzioni vengono combinate con una media pesata che dà alle donne peso 2/3 e agli uomini peso 1/3 e si prende l'etichetta con lo score più alto. I pesi invertono quelli nel gender-agnostic dove con 3 donne e 6 uomini, le donne pesano 1/3 e gli uomini 2/3. Il gruppo F, meno numeroso, diventa così quello con maggiore influenza sull'etichetta finale.
- **Gestione dei pareggi**: quando c'è parità tra le etichette il valore di `label` viene impostato a `NaN`. Per il nostro studio è inutile tenere conto delle immagini 

**Risultati tra le strategie**:

### Pareggi
 
| Strategia | v1 valide | v1 pareggi | v2 valide | v2 pareggi |
|---|---|---|---|---|
| agnostic | 3738 | 47 (1,24%) | 2158 | 277 (11,38%) |
| debiased | 3690 | 95 (2,51%) | 2384 | 51 (2,09%) |
| female biased | 3670 | 115 (3,04%) | 2435 | 0 (0%) |
 
 
### Confronti tra strategie
 
| Confronto | Versione | Casi validi | Disaccordi | % cambio | Sensibile → Non sensibile | Non sensibile → Sensibile |
|---|---|---|---|---|---|---|
| agnostic → debiased | v1 | 3645 | 201 | 5,51% | 201 | 0 |
| agnostic → female biased | v1 | 3625 | 302 | 8,33% | 257 | 45 |
| debiased → female biased | v1 | 3577 | 8 | 0,22% | 6 | 2 |
| agnostic → debiased | v2 | 2107 | 14 | 0,66% | 13 | 1 |
| agnostic → female biased | v2 | 2158 | 191 | 8,85% | 169 | 22 |
| debiased → female biased | v2 | 2384 | 126 | 5,29% | 106 | 20 |
 
Dare più peso alle donne sposta le etichette soprattutto da `Sensibile` a `Non sensibile`, il gruppo F assegna "Sensibile" meno spesso del gruppo M.
