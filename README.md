# Analisi delle annotazioni di sensibilità delle immagini e studio del gender bias

Progetto di stage — analisi delle annotazioni raccolte sul dataset di immagini S4S rispetto alla categoria **Sensibilità**, con l'obiettivo di studiare l'accordo tra annotatori e l'eventuale presenza di un bias di genere nelle etichette assegnate, in vista dell'addestramento di modelli di classificazione.

## Obiettivo

Analizzare le annotazioni effettuate da diversi annotatori su un dataset di immagini rispetto alla categoria *Sensibilità*, per capire:

1. quanto gli annotatori sono d'accordo tra loro nel complesso;
2. se l'accordo e la distribuzione delle etichette cambiano in base al genere dell'annotatore (analisi intra-genere);
3. come queste evidenze debbano informare la costruzione della ground truth da usare per addestrare i modelli di classificazione (ipotesi *gender-agnostic* vs *gender-debiased*).

Il lavoro è stato indicato dal relatore in tre fasi:

- **Fase 1** — statistiche descrittive e Cohen's kappa considerando tutti gli annotatori insieme.
- **Fase 2** — stesse analisi separando gli annotatori per genere (intra-genere).
- **Fase 3** (notebook separati) — costruzione delle etichette *gender-agnostic* e *gender-debiased* (fatto) e successivo training dei modelli su cluster Slurm del laboratorio Dijkstra (da avviare).

## Dataset

I dati grezzi di annotazione sono in `data/`:

- `data/Immagini S4S-annotation.csv` (dataset originale)
- `data/Immagini S4S nuove-annotation.csv` (immagini nuove, batch successivo)

Colonne rilevanti:

| Colonna | Descrizione |
|---|---|
| `email` | indirizzo email dell'annotatore (identificativo) |
| `task_name` | nome del task |
| `tag_category_name` | categoria della tag assegnata (`Sensibilità`, `Corrispondenza testo/immagine`) |
| `tag_name` | valore assegnato all'interno della categoria |
| `uri` | identificativo dell'immagine annotata |

Ai fini di questa analisi si considerano solo le annotazioni relative alla categoria **Sensibilità**. Unendo i due file (usati insieme in `gender_bias_analysis.ipynb`), il dataset grezzo contiene:

- **51.234 annotazioni totali**
- **11 annotatori**
- **6.220 immagini**

Due annotatori sono stati esclusi da tutte le analisi per contributo trascurabile: `rpensa@gmail.com` (10 annotazioni) e `ruggero.pensa@unito.it` (114 annotazioni). Il dataset "pulito" (`df_sens_clean`) usato da qui in poi ha quindi **9 annotatori**, **51.110 annotazioni** e sempre 6.220 immagini.

Il genere degli annotatori **non è presente nei dati originali**: è stato ricostruito manualmente a partire dall'indirizzo email tramite una mappatura esterna (`gender_map`), poiché gli annotatori sono persone note del gruppo di lavoro. Questo è un limite metodologico da esplicitare in tesi (vedi [Limitazioni](#limitazioni)). La mappatura è applicata in [`assign-gender.ipynb`](assign-gender.ipynb), che esporta le annotazioni con la colonna `gender` aggiunta in `data/Immagini S4S-annotation gender.csv` e `data/Immagini S4S nuove-annotation gender.csv` (usate poi da `training.ipynb`).

## Metodologia

Notebook di riferimento: [`gender_bias_analysis.ipynb`](gender_bias_analysis.ipynb) per la Fase 1 e la Fase 2; [`assign-gender.ipynb`](assign-gender.ipynb) e [`training.ipynb`](training.ipynb) per la Fase 3.

### Fase 1 — Statistiche descrittive e accordo, tutti gli annotatori insieme

1. **Caricamento e unione dei dati**, filtro sulla categoria Sensibilità.
2. **Numero di annotazioni per annotatore** (sul dataset grezzo, 11 annotatori): il contributo non è uniforme (media ≈4.658, min 10, max 6.220 annotazioni). 7 annotatori hanno valutato tutte le 6.220 immagini, 2 solo una parte del dataset, e 2 hanno fornito un numero di annotazioni molto ridotto.
3. **Numero di annotatori per immagine**: varia da 7 a 10, con media ≈8,2.
4. **Rimozione degli annotatori con contributo trascurabile**: `rpensa@gmail.com` (10 annotazioni) e `ruggero.pensa@unito.it` (114 annotazioni) sono esclusi dalle analisi successive → dataset ridotto a **9 annotatori** (`df_sens_clean`).
5. **Distribuzione delle etichette** (sul dataset pulito): *Non sensibile* 70,74% (36.155), *Sensibile* 28,29% (14.460), *Non so* 0,97% (495) — dataset sbilanciato verso la classe non sensibile. La distribuzione varia molto da annotatore ad annotatore (es. da ~3% a ~39% di "Sensibile"), segno che il criterio di classificazione non è omogeneo.
6. **Accordo per immagine** (frazione di annotatori concordi sull'etichetta più frequente): media ≈0,83, mediana ≈0,89; il 40,8% delle immagini ha accordo massimo (1,0).
7. **Cohen's kappa a coppie** (`pairwise_kappa`, funzione definita nel notebook): poiché Cohen's kappa è definito per coppie di annotatori e non tutti hanno annotato lo stesso sottoinsieme di immagini, il kappa viene calcolato per ogni coppia sulle sole immagini annotate da entrambi (36 coppie possibili su 9 annotatori). L'accordo complessivo è riassunto come media/mediana/media pesata (per numero di immagini in comune) dei kappa a coppie — **non** un kappa multi-annotatore aggregato (nota metodologica esplicita nel notebook).
   - Kappa medio (non pesato): **0,339**
   - Kappa mediano: **0,298**
   - Kappa medio pesato: **0,370**
   - Interpretazione: accordo **scarso/moderato**; la maggior parte delle coppie si concentra nella fascia scarso–moderato, con solo un piccolo gruppo di coppie molto allineate (~0,85–0,90).

### Fase 2 — Statistiche descrittive e accordo, intra-genere

1. **Mappatura genere → annotatore**: sui 9 annotatori rimasti, 6 "M" e 3 "F" (dizionario compilato a mano nel notebook).
2. **Volume di annotazioni per genere**: M = 34.885, F = 16.225 (riflette il diverso numero di annotatori nei due gruppi); il numero medio di annotazioni per annotatore è simile tra i gruppi (F ≈5.408, M ≈5.814), con più variabilità nel gruppo M (std ≈994) per la presenza di un annotatore con un numero ridotto di annotazioni.
3. **Distribuzione delle etichette per genere**:
   - F: Non sensibile 80,68%, Sensibile 18,32%, Non so 0,99%
   - M: Non sensibile 66,11%, Sensibile 32,93%, Non so 0,96%
   - Gli annotatori M assegnano "Sensibile" quasi il doppio delle volte rispetto alle annotatrici F.
4. **Variabilità individuale per genere** (percentuale di "Sensibile" per annotatore): mediana F = 20,69% (3 annotatrici), mediana M = 36,06% (6 annotatori); variabilità interna maggiore nel gruppo M (std ≈13,76 vs ≈7,87).
5. **Immagini con massimo disaccordo tra generi**: 61 immagini (0,98% del totale) mostrano una differenza del 100% tra la quota di annotatori M e F che le classificano come "Sensibile".
6. **Accordo Cohen's kappa per tipo di coppia** (stessa funzione `pairwise_kappa`, applicata a coppie classificate come M-M, F-F, M-F):
   - F-F: kappa medio 0,449 (3 coppie)
   - M-M: kappa medio 0,386 (15 coppie)
   - M-F: kappa medio 0,282 (18 coppie)
   - Le coppie dello stesso genere sono più concordi delle coppie miste.
7. **Accordo percentuale grezzo** (senza correzione per il caso, calcolato come frazione di etichette coincidenti su tutte le coppie di giudizi M×F, M×M, F×F sulla stessa immagine): F-F 0,82, M-M 0,76, M-F 0,72 — risultato coerente con il kappa.
8. **Kappa intra-genere** (kappa a coppie calcolato separatamente entro ciascun gruppo): F kappa medio 0,449 (mediano 0,482, pesato 0,455, 3 coppie); M kappa medio 0,386 (mediano 0,301, pesato 0,437, 15 coppie). Il gruppo M mostra più variabilità interna (una coppia quasi perfettamente allineata e un annotatore molto disallineato), il gruppo F è più uniforme ma meno rappresentativo per la bassa numerosità.

## Limitazioni

- Il **genere è stato inferito manualmente** dagli indirizzi email/identità note, non è un dato dichiarato nel dataset originale.
- Il kappa "complessivo" e quello "intra-genere" sono **medie di kappa pairwise**, non un kappa multi-annotatore aggregato (es. Fleiss' kappa); è una scelta metodologica esplicitata nel notebook.
- Il gruppo delle annotatrici F è **numericamente piccolo** (3 persone, 3 coppie), quindi le stime di accordo intra-F sono meno robuste rispetto a quelle del gruppo M (6 persone, 15 coppie).
- La prevalenza sbilanciata delle classi (Non sensibile >> Sensibile) può influenzare il valore del kappa (effetto noto della paradossalità del kappa in presenza di forte sbilanciamento).
- Due annotatori (`rpensa@gmail.com`, 10 annotazioni, e `ruggero.pensa@unito.it`, 114 annotazioni) sono stati esclusi dalle analisi per contributo trascurabile.

## Conclusioni (Fase 1 + Fase 2)

Il dataset pulito (51.110 annotazioni su 6.220 immagini, 9 annotatori) è dominato dalla classe "Non sensibile" (~70,7%), mentre "Sensibile" costituisce ~28,3%. Nonostante un'ampia quota di immagini con consenso elevato (~40,8% con accordo massimo), l'accordo inter-annotatore a coppie è solo scarso/moderato (kappa medio ≈0,34, mediano ≈0,30), a indicare una soggettività non trascurabile nel giudizio. L'analisi intra-genere mostra che le coppie dello stesso genere sono mediamente più concordi delle coppie miste, e che gli annotatori di genere M etichettano "Sensibile" con frequenza sistematicamente maggiore rispetto alle annotatrici F — un pattern coerente sia nel Cohen's kappa sia nell'accordo percentuale grezzo, e quindi un indizio non banale di un possibile gender bias nella costruzione delle etichette.

## Fase 3 — costruzione delle etichette gender-agnostic / gender-debiased

Notebook: [`assign-gender.ipynb`](assign-gender.ipynb) → [`training.ipynb`](training.ipynb).

`assign-gender.ipynb` applica la stessa esclusione di Fase 1 (`rpensa@gmail.com`, `ruggero.pensa@unito.it`) separatamente ai due dataset (originale e nuove immagini), assegna il genere e salva il risultato in `data/`:

- dataset originale: 34.065 annotazioni, 9 annotatori, 3.785 immagini
- immagini nuove: 17.045 annotazioni, 7 annotatori (il gruppo F non è coperto dalle immagini nuove nello stesso modo: alcuni annotatori non hanno partecipato a questo batch), 2.435 immagini

**Definizione operativa scelta per le due ipotesi di etichettatura** (risolve il punto lasciato aperto dal relatore su "come costruire il debiased"):

- **gender-agnostic**: per ogni immagine, l'etichetta è quella con il maggior numero di voti considerando tutti gli annotatori insieme, senza distinzione di genere (maggioranza assoluta grezza).
- **gender-debiased**: per ogni immagine si calcola prima la distribuzione delle etichette *separatamente* nel gruppo M e nel gruppo F (normalizzata a 1 entro ciascun gruppo), poi si fa la media delle due distribuzioni dando **peso uguale ai due gruppi** (indipendentemente dal numero di annotatori in ciascuno) e si prende l'etichetta con lo score medio più alto. In questo modo il gruppo M (più numeroso) non "pesa" più del gruppo F nella determinazione dell'etichetta finale.
- **Gestione dei pareggi**: quando c'è parità tra le etichette con punteggio massimo (nella maggioranza grezza o nello score medio per gruppo), il valore di `label` viene impostato a `NaN`. **Nota implementativa**: la riga dell'immagine resta comunque nel CSV finale (non viene eliminata) — chi userà questi dataset per il training deve applicare un `dropna()` sulla colonna `label` a valle.

**Risultati del confronto tra le due strategie**:

- le due etichette coincidono nel **93,39%** delle immagini del dataset originale (250 disaccordi su 3.785) e nell'**88,09%** delle immagini nuove (290 disaccordi su 2.435).
- pareggi (etichetta impostata a `NaN`): dataset originale — 47 su gender-agnostic, 90 su gender-debiased; immagini nuove — 16 su gender-agnostic, 57 su gender-debiased. Il metodo debiased produce sistematicamente più pareggi, perché mediare le proporzioni tra due gruppi di dimensione diversa rende più facile arrivare a un pareggio esatto.
- quando le etichette differiscono, il cambiamento avviene **quasi sempre in direzione Sensibile → Non sensibile** (dataset originale: 246 casi Sensibile→Non sensibile contro 4 nell'altro verso; immagini nuove: 270 contro 20): la strategia gender-agnostic tende ad assegnare "Sensibile" più spesso della gender-debiased, verosimilmente per il maggior peso implicito del gruppo M (più numeroso) nella maggioranza grezza — coerente con quanto osservato in Fase 2 (gli annotatori M etichettano "Sensibile" più spesso).
- i dataset finali sono salvati in `train/`: `Dataset agnostic.csv`, `Dataset debiased.csv` (dataset originale, 3.785 righe) e `Dataset agnostic nuove.csv`, `Dataset debiased nuove.csv` (immagini nuove, 2.435 righe) — inclusi i pareggi con `label` vuota, da filtrare prima del training.

**Ancora da fare**: l'addestramento vero e proprio dei modelli di classificazione delle immagini sulle due versioni della ground truth non è ancora stato avviato — `training.ipynb` per ora costruisce solo le etichette, non allena modelli. Il training va eseguito sui cluster del laboratorio Dijkstra tramite code batch Slurm:

- accesso: `ssh` a `slurm.educ.di.unito.it` con le credenziali dei laboratori didattici del Dipartimento;
- finestre di utilizzo delle code: lun–ven 18:00–08:00, sab–dom tutto il giorno, 24/12–06/01 tutto il giorno; **nel mese di agosto le code sono utilizzabili senza limiti orari**.

## Struttura del repository

- [`gender_bias_analysis.ipynb`](gender_bias_analysis.ipynb) — Fase 1 e Fase 2: statistiche descrittive e Cohen's kappa, complessivo e intra-genere.
- [`assign-gender.ipynb`](assign-gender.ipynb) — associa il genere a ciascun annotatore ed esporta le annotazioni arricchite in `data/`.
- [`training.ipynb`](training.ipynb) — Fase 3: costruisce e confronta le etichette gender-agnostic e gender-debiased, esporta i dataset finali in `train/`.
- `data/` — dataset grezzi di annotazione (`Immagini S4S-annotation.csv`, `Immagini S4S nuove-annotation.csv`) e le rispettive versioni con genere assegnato (`*gender.csv`).
- `train/` — dataset etichettati pronti per il training (`Dataset agnostic.csv`, `Dataset debiased.csv` e le rispettive versioni "nuove").

## Come riprodurre l'analisi

Ordine di esecuzione dei notebook:

1. `gender_bias_analysis.ipynb` — Fase 1 e Fase 2 (statistiche e kappa). La cella con `gender_map` richiede che la mappatura email→genere sia già compilata (è già presente nel notebook per i 9 annotatori del dataset attuale).
2. `assign-gender.ipynb` — legge i CSV grezzi da `data/` e genera le versioni con la colonna `gender`.
3. `training.ipynb` — legge i CSV con genere da `data/` e produce i dataset etichettati in `train/`.
