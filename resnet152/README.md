# Risultati — ResNet152

## Obiettivo

Confrontare due strategie di etichettatura della sensibilità delle immagini
(sensibile / non sensibile):

- **gender-agnostic**: media grezza di tutti i giudizi
- **gender-debiased**: i due generi di annotatori pesano 50/50
  nell'aggregazione, indipendentemente da quanti annotatori ci sono per
  ciascun genere.

**il metodo di aggregazione delle etichette cambia in
modo misurabile il comportamento di un classificatore addestrato su quei
dati?**

## Dataset

**Allineamento dei casi ambigui.** Quando il consenso tra annotatori era
esattamente 0.5/0.5, la label risultante è NaN. Poiché i casi ambigui non
coincidono tra le due versioni, è stata calcolata l'unione degli uri
ambigui in agnostic O debiased, ed esclusa da **entrambe** le versioni, per
garantire che i due dataset finali contengano esattamente le stesse
immagini.

| | Conteggio |
|---|---|
| Uri totali | 6220 |
| NaN solo in agnostic | 69 |
| NaN solo in debiased | 141 |
| NaN in entrambe le versioni | 2 |
| **Totale uri esclusi** | **212** |
| **Uri rimanenti, allineati** | **6008** |

**Distribuzione delle classi** (dataset pulito, 6008 immagini):

| | Non sensibile | Sensibile | Rapporto |
|---|---|---|---|
| agnostic | 4393 | 1615 | 2.7 : 1 |
| debiased | 4791 | 1217 | 3.9 : 1 |

Il ribilanciamento per genere degli annotatori sposta
immagini dalla classe "sensibile" a "non sensibile": la classe minoritaria
si riduce del **24.6%** (1615 → 1217 esempi), aggravando lo sbilanciamento
già presente nel dataset.

## Risultati

| Metrica | Agnostic | Debiased |
|---|---|---|
| Accuracy | 0.8571 | 0.8787 |
| F1 (classe sensibile) | **0.7278** | **0.6697** |
| Recall (classe sensibile) | 0.7667 | 0.6549 |
| Precision (classe sensibile) | 0.693 | 0.685 |

**Confusion matrix — agnostic** (righe: vero, colonne: predetto; 0=non sensibile, 1=sensibile):
```
          pred 0   pred 1
true 0      401       51
true 1       35      115
```

**Confusion matrix — debiased**:
```
          pred 0   pred 1
true 0      455       34
true 1       39       74
```

## Interpretazione 

Il modello addestrato sulle etichette *debiased* ottiene un'**accuracy più alta** rispetto al modello *agnostic* (**87.9%** contro **85.7%**). Tuttavia, ottiene risultati peggiori nel riconoscere la classe *sensibile*: l'**F1-score** diminuisce dell'**8.0%** e il **recall** del **14.6%**.

Una prima spiegazione riguarda lo **sbilanciamento delle classi**. Nella versione *debiased*, la classe *non sensibile* è molto più numerosa rispetto alla classe *sensibile* (rapporto **3.9:1** contro **2.7:1** nella versione *agnostic*). In questa situazione, un modello può ottenere un'**accuracy complessiva più alta** semplicemente perché tende a predire più spesso la classe maggioritaria, cioè *non sensibile*. Questo può però peggiorare la capacità di riconoscere correttamente i contenuti sensibili, come mostrano il **recall** e l'**F1-score**.

Il ribilanciamento in base al genere degli annotatori contribuisce a questo problema: nella versione *debiased*, il numero di esempi della classe *sensibile* diminuisce del **24.6%**, passando da **1615 a 1217**. Di conseguenza, il dataset diventa ancora più sbilanciato.

Tuttavia, la differenza tra i due metodi non sembra dipendere solo dal numero di esempi. L'analisi dei dati mostra infatti che il debiasing fa emergere più chiaramente i **disaccordi tra annotatori**. I casi completamente ambigui, con consenso **0.5/0.5**, passano da **69** nella media grezza a **141** nella versione *debiased*, quindi più del doppio.

Questo suggerisce che esistano alcune immagini giudicate in modo diverso a seconda del genere degli annotatori. Nella versione *agnostic*, l'opinione del gruppo più numeroso può avere un peso maggiore e determinare l'etichetta finale. Se, come osservato nei dati, gli uomini tendono a classificare più spesso un'immagine come *sensibile*, alcuni casi incerti possono quindi essere etichettati come sensibili.

Nella versione *debiased*, invece, il peso dei due generi viene reso uguale. In questo modo, i disaccordi diventano più evidenti: alcuni casi risultano ambigui e vengono esclusi dal dataset, mentre altri possono ricevere un'etichetta diversa.

Di conseguenza, la classe *sensibile* nella versione *agnostic* non è solo più grande, ma potrebbe contenere anche più immagini *borderline*, cioè casi sui quali gli annotatori non sono completamente d'accordo. Il modello *agnostic* viene quindi addestrato su una **definizione più ampia** della classe *sensibile*, mentre il modello *debiased* viene addestrato su una **definizione più ristretta e conservativa**.

Questa differenza potrebbe contribuire a spiegare il calo del **recall** e dell'**F1-score**. Il modello *debiased* potrebbe essere meno propenso a classificare come sensibili i casi meno chiari o più vicini al confine tra le due classi. Allo stesso tempo, il maggiore sbilanciamento delle classi può contribuire all'aumento dell'**accuracy complessiva**.

Per questo motivo, l'**accuracy da sola non è sufficiente** per stabilire quale metodo di etichettatura funzioni meglio. Se l'obiettivo è non perdere contenuti sensibili, sono particolarmente importanti il **recall** e l'**F1-score** della classe *sensibile*. Da questo punto di vista, il modello *debiased* ottiene risultati peggiori.

Questo non significa che il debiasing sia un approccio sbagliato. Al contrario, corregge un **problema reale di rappresentazione tra i generi degli annotatori** e rende visibili disaccordi che nella media grezza possono rimanere nascosti. I risultati suggeriscono però un possibile **compromesso**: rendere la rappresentazione degli annotatori più equilibrata può modificare non solo il numero di esempi nelle classi, ma anche il modo in cui viene definita la classe *sensibile*. Questa modifica può avere un **costo in termini di prestazioni del modello**, soprattutto nella capacità di riconoscere i contenuti sensibili.