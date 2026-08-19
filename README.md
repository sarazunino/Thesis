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

I dati provengono da due file CSV di annotazione, uniti per l'analisi:

- `Immagini S4S-annotation.csv`
- `Immagini S4S nuove-annotation.csv`

Colonne rilevanti:

| Colonna | Descrizione |
|---|---|
| `email` | indirizzo email dell'annotatore (identificativo) |
| `task_name` | nome del task |
| `tag_category_name` | categoria della tag assegnata (`Sensibilità`, `Corrispondenza testo/immagine`) |
| `tag_name` | valore assegnato all'interno della categoria |
| `uri` | identificativo dell'immagine annotata |

Ai fini di questa analisi si considerano solo le annotazioni relative alla categoria **Sensibilità**. Dopo l'unione dei due file, il dataset filtrato contiene:

- **51.234 annotazioni totali**
- **11 annotatori**
- **6.220 immagini**

Il genere degli annotatori **non è presente nei dati originali**: è stato ricostruito manualmente a partire dall'indirizzo email tramite una mappatura esterna (`gender_map`), poiché gli annotatori sono persone note del gruppo di lavoro. Questo è un limite metodologico da esplicitare in tesi (vedi [Limitazioni](#limitazioni)). La mappatura è applicata in [`assign-gender.ipynb`](assign-gender.ipynb), che esporta le annotazioni con la colonna `gender` aggiunta in `data/Immagini S4S-annotation gender.csv` e `data/Immagini S4S nuove-annotation gender.csv` (usate poi da `training.ipynb`).

## Metodologia

Notebook di riferimento: [`gender_bias_analysis.ipynb`](gender_bias_analysis.ipynb) per la Fase 1 e la Fase 2; [`assign-gender.ipynb`](assign-gender.ipynb) e [`training.ipynb`](training.ipynb) per la Fase 3.

### Fase 1 — Statistiche descrittive e accordo, tutti gli annotatori insieme

1. **Caricamento e unione dei dati**, filtro sulla categoria Sensibilità.
2. **Numero di annotazioni per annotatore**: il contributo non è uniforme (media ≈4.658, min 10, max 6.220 annotazioni). 7 annotatori hanno valutato tutte le 6.220 immagini, 2 solo una parte del dataset, e 2 hanno fornito un numero di annotazioni molto ridotto.
3. **Numero di annotatori per immagine**: varia da 7 a 10, con media ≈8,2.
4. **Rimozione degli annotatori con contributo trascurabile**: `rpensa@gmail.com` (10 annotazioni) è escluso dalle analisi successive → dataset ridotto a 10 annotatori (`df_sens_clean`).
5. **Distribuzione delle etichette**: *Non sensibile* 70,73%, *Sensibile* 28,31%, *Non so* 0,97% — dataset sbilanciato verso la classe non sensibile. La distribuzione varia molto da annotatore ad annotatore (es. da ~3% a ~39% di "Sensibile"), segno che il criterio di classificazione non è omogeneo.
6. **Accordo per immagine** (frazione di annotatori concordi sull'etichetta più frequente): media ≈0,83, mediana ≈0,89; il 40,8% delle immagini ha accordo massimo (1,0).
7. **Cohen's kappa a coppie** (`pairwise_kappa`, funzione definita nel notebook): poiché Cohen's kappa è definito per coppie di annotatori e non tutti hanno annotato lo stesso sottoinsieme di immagini, il kappa viene calcolato per ogni coppia sulle sole immagini annotate da entrambi. L'accordo complessivo è riassunto come media/mediana/media pesata (per numero di immagini in comune) dei kappa a coppie — **non** un kappa multi-annotatore aggregato (nota metodologica esplicita nel notebook).
   - Kappa medio (non pesato): **0,364**
   - Kappa mediano: **0,370**
   - Kappa medio pesato: **0,370**
   - Interpretazione: accordo **scarso/moderato**; la maggior parte delle coppie si concentra tra 0,1 e 0,6, con solo un piccolo gruppo di coppie molto allineate (~0,85–0,90).

### Fase 2 — Statistiche descrittive e accordo, intra-genere

1. **Mappatura genere → annotatore**: 7 annotatori "M", 3 annotatrici "F" (dizionario compilato a mano nel notebook).
2. **Volume di annotazioni per genere**: M = 34.999, F = 16.225 (riflette il diverso numero di annotatori nei due gruppi); il numero medio di annotazioni per annotatore è simile tra i gruppi (F ≈5.408, M ≈5.000), ma il gruppo M ha più variabilità per la presenza di annotatori con pochissime annotazioni.
3. **Distribuzione delle etichette per genere**:
   - F: Non sensibile 80,68%, Sensibile 18,32%, Non so 0,99%
   - M: Non sensibile 66,10%, Sensibile 32,94%, Non so 0,95%
   - Gli annotatori M assegnano "Sensibile" quasi il doppio delle volte rispetto alle annotatrici F.
4. **Variabilità individuale per genere** (percentuale di "Sensibile" per annotatore): mediana F = 20,69%, mediana M = 36,19%; variabilità interna maggiore nel gruppo M.
5. **Immagini con massimo disaccordo tra generi**: 61 immagini (0,98% del totale) mostrano una differenza del 100% tra la quota di annotatori M e F che le classificano come "Sensibile".
6. **Accordo Cohen's kappa per tipo di coppia** (stessa funzione `pairwise_kappa`, applicata a coppie classificate come M-M, F-F, M-F):
   - F-F: kappa medio 0,449 (3 coppie)
   - M-M: kappa medio 0,413 (21 coppie)
   - M-F: kappa medio 0,303 (21 coppie)
   - Le coppie dello stesso genere sono più concordi delle coppie miste.
7. **Accordo percentuale grezzo** (senza correzione per il caso, calcolato come frazione di etichette coincidenti su tutte le coppie di giudizi M×F, M×M, F×F sulla stessa immagine): F-F 0,82, M-M 0,76, M-F 0,72 — risultato coerente con il kappa.
8. **Kappa intra-genere** (kappa a coppie calcolato separatamente entro ciascun gruppo): F kappa medio 0,449 (mediano 0,482, pesato 0,455); M kappa medio 0,413 (mediano 0,511, pesato 0,437). Il gruppo M mostra più variabilità interna (una coppia quasi perfettamente allineata e un annotatore molto disallineato), il gruppo F è più uniforme ma meno rappresentativo per la bassa numerosità.

## Limitazioni

- Il **genere è stato inferito manualmente** dagli indirizzi email/identità note, non è un dato dichiarato nel dataset originale.
- Il kappa "complessivo" e quello "intra-genere" sono **medie di kappa pairwise**, non un kappa multi-annotatore aggregato (es. Fleiss' kappa); è una scelta metodologica esplicitata nel notebook.
- Il gruppo delle annotatrici F è **numericamente piccolo** (3 persone, 3 coppie), quindi le stime di accordo intra-F sono meno robuste rispetto a quelle del gruppo M (7 persone, 21 coppie).
- La prevalenza sbilanciata delle classi (Non sensibile >> Sensibile) può influenzare il valore del kappa (effetto noto della paradossalità del kappa in presenza di forte sbilanciamento).
- Un annotatore (`rpensa@gmail.com`, 10 annotazioni) è stato escluso dalle analisi per contributo trascurabile.

## Conclusioni (Fase 1 + Fase 2)

Il dataset (51.234 annotazioni su 6.220 immagini) è dominato dalla classe "Non sensibile" (~70,7%), mentre "Sensibile" costituisce ~28,3%. Nonostante un'ampia quota di immagini con consenso elevato (~40,8% con accordo massimo), l'accordo inter-annotatore a coppie è solo moderato (kappa medio ≈0,36), a indicare una soggettività non trascurabile nel giudizio. L'analisi intra-genere mostra che le coppie dello stesso genere sono mediamente più concordi delle coppie miste, e che gli annotatori di genere M etichettano "Sensibile" con frequenza sistematicamente maggiore rispetto alle annotatrici F — un pattern coerente sia nel Cohen's kappa sia nell'accordo percentuale grezzo, e quindi un indizio non banale di un possibile gender bias nella costruzione delle etichette.

## Fase 3 — costruzione delle etichette gender-agnostic / gender-debiased

Notebook: [`assign-gender.ipynb`](assign-gender.ipynb) → [`training.ipynb`](training.ipynb).

**Definizione operativa scelta per le due ipotesi di etichettatura** (risolve il punto lasciato aperto dal relatore su "come costruire il debiased"):

- **gender-agnostic**: per ogni immagine, l'etichetta è quella con il maggior numero di voti considerando tutti gli annotatori insieme, senza distinzione di genere (maggioranza assoluta grezza).
- **gender-debiased**: per ogni immagine si calcola prima la distribuzione delle etichette *separatamente* nel gruppo M e nel gruppo F (normalizzata a 1 entro ciascun gruppo), poi si fa la media delle due distribuzioni dando **peso uguale ai due gruppi** (indipendentemente dal numero di annotatori in ciascuno) e si prende l'etichetta con lo score medio più alto. In questo modo il gruppo M (7 annotatori) non "pesa" più del gruppo F (3 annotatori) nella determinazione dell'etichetta finale.
- **Gestione dei pareggi**: quando c'è parità tra "Sensibile" e "Non sensibile" (nella maggioranza grezza o nello score medio per gruppo), l'etichetta viene impostata a `NaN` e l'immagine è esclusa dai dataset finali, perché non è possibile assegnare un'etichetta univoca in modo affidabile.

**Risultati del confronto tra le due strategie**:

- le due etichette coincidono nel **93,42%** delle immagini del dataset originale e nell'**88,09%** delle immagini nuove; cambiano rispettivamente nel 6,58% e nell'11,91% dei casi.
- quando le etichette differiscono, il cambiamento avviene **prevalentemente in direzione Sensibile → Non sensibile**: la strategia gender-agnostic tende ad assegnare "Sensibile" più spesso della gender-debiased, verosimilmente per il maggior peso implicito del gruppo M (più numeroso) nella maggioranza grezza — coerente con quanto osservato in Fase 2 (gli annotatori M etichettano "Sensibile" più spesso).
- i dataset finali puliti (senza i casi di pareggio) sono salvati in `train/`: `Dataset agnostic.csv`, `Dataset debiased.csv` (dataset originale) e `Dataset agnostic nuove.csv`, `Dataset debiased nuove.csv` (immagini nuove).

## Struttura del repository

- [`gender_bias_analysis.ipynb`](gender_bias_analysis.ipynb) — Fase 1 e Fase 2: statistiche descrittive e Cohen's kappa, complessivo e intra-genere.
- [`assign-gender.ipynb`](assign-gender.ipynb) — associa il genere a ciascun annotatore ed esporta le annotazioni arricchite in `data/`.
- [`training.ipynb`](training.ipynb) — Fase 3: costruisce e confronta le etichette gender-agnostic e gender-debiased, esporta i dataset finali in `train/`.
- `Immagini S4S-annotation.csv`, `Immagini S4S nuove-annotation.csv` — dataset grezzi di annotazione (radice del progetto).
- `data/` — annotazioni con genere assegnato (`*gender.csv`).
- `train/` — dataset etichettati pronti per il training (`Dataset agnostic.csv`, `Dataset debiased.csv` e le rispettive versioni "nuove").
- `photos/` — un piccolo campione di immagini usato nel notebook di analisi per ispezionare visivamente i casi di massimo disaccordo tra generi.

## Come riprodurre l'analisi

Ordine di esecuzione dei notebook:

1. `gender_bias_analysis.ipynb` — Fase 1 e Fase 2 (statistiche e kappa). La cella con `gender_map` richiede che la mappatura email→genere sia già compilata (è già presente nel notebook per gli 11 annotatori del dataset attuale).
2. `assign-gender.ipynb` — genera i CSV in `data/` con la colonna `gender`.
3. `training.ipynb` — legge i CSV di `data/` e produce i dataset etichettati in `train/`.
