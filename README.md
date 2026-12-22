# Machine Learning Comparative Analysis

Questo repository contiene script di esempio per l'analisi comparativa delle prestazioni di vari modelli di machine learning su dati agricoli sintetici e su campi veri visti dal satellite.

Pagina dal vivo: https://amrierscuo.github.io/ML/

## Script

1. **_Comparative_Performance_Analysis_of_Various_Machine_Learning_Models_on_Synthetic_Agricultural_Data_**
   - Descrizione: Questo script confronta le prestazioni di diversi modelli di machine learning (tra cui FLDA, QDA, Regression Logistica, Random Forest, SVM e Neural Network) su un dataset sintetico rappresentativo di dati agricoli. Include la visualizzazione delle matrici di confusione e l'analisi delle prestazioni con metriche come accuratezza, precisione, richiamo e F1-score. La run viene fatta 1 volta.
   - File: `1_Comparative_Performance_Analysis_of_Various_Machine_Learning_Models_on_Synthetic_Agricultural_Data.py`

2. **_Repeated_Evaluation_of_Machine_Learning_Models_for_Consistency_Analysis_on_Synthetic_Agricultural_Data_**
   - Descrizione: Questo script esegue una valutazione ripetuta di vari modelli di machine learning per analizzare la consistenza delle loro prestazioni. Vengono eseguiti più cicli di addestramento e valutazione per calcolare le medie e le deviazioni standard delle metriche di prestazione, nonché per analizzare la relazione tra il tempo di esecuzione e l'accuratezza. La run viene fatta 100 volte, ogni volta con una divisione diversa tra training e test set.
   - File: `2_Repeated_100_Evaluation_of_Machine_Learning_Models_for_Consistency_Analysis_on_Synthetic_Agricultural_Data.py`

3. **_Feature_Importance_and_Learning_Curves_of_Machine_Learning_Models_on_Synthetic_Agricultural_Data_**
   - Descrizione: Questo script misura quali indici servono davvero a ogni modello (quanta accuratezza si perde mescolando i valori di un indice), confronta il modello migliore con gli altri con un test statistico su 30 divisioni e calcola come cresce l'accuratezza da 50 a 2000 campioni di training.
   - File: `3_Feature_Importance_and_Learning_Curves_of_Machine_Learning_Models_on_Synthetic_Agricultural_Data.py`

4. **_Real_Crop_Fields_Evaluation_of_Machine_Learning_Models_on_Satellite_Data_**
   - Descrizione: Questo script prova gli stessi sei modelli su 2870 campi agricoli veri, visti dal satellite: devono riconoscere quali sono coltivati a patate. Ogni zona viene giudicata da modelli addestrati sulle altre zone. Salva i risultati, la mappa degli errori e la mappa in formato GeoJSON.
   - File: `4_Real_Crop_Fields_Evaluation_of_Machine_Learning_Models_on_Satellite_Data.py`

I dataset sintetici utilizzati negli script 1, 2 e 3 sono generati utilizzando distribuzioni normali per rappresentare vari indici agricoli (NDVI, WSI, CCI, SRI, LFI). Le etichette di classe sono create in base a semplici logiche di soglia, e i dati mancanti sono riempiti con la media delle rispettive colonne, calcolata solo sul training set.

## Risultati sui dati sintetici

Accuratezza media su 100 divisioni dello script 2 (200 campioni), e con 2000 campioni di training nello script 3:

| Modello | 200 campioni | 2000 campioni di training |
| --- | --- | --- |
| Random Forest | 95.0% ± 2.7 | 95.9% |
| SVM | 82.7% ± 4.1 | 90.0% |
| Neural Network | 81.6% ± 4.6 | 94.5% |
| QDA | 81.2% ± 4.8 | 86.3% |
| Logistic Regression | 70.0% ± 5.3 | 76.8% |
| FLDA | 69.9% ± 5.3 | 76.8% |

Rispondendo sempre con la classe più comune si ottiene il 57.5%. Il massimo raggiungibile è circa il 96%, perché un campione su dieci non ha valori e la sua classe si può solo indovinare.

![Importanza degli indici e curve di apprendimento](results/3_importance_and_learning_curves.png)

### Cosa significano

![Errori su 100 campioni per ogni modello](results/mistakes.png)

- **La differenza tra i modelli è reale.** Nelle 30 divisioni dello script 3 (figura sopra) il Random Forest sbaglia 6 campioni su 100 e gli altri da 15 a 24. Rispondendo sempre con la classe più comune gli errori sarebbero 39. Il test statistico dello script 3 indica che il vantaggio difficilmente è un caso (p < 0.03 contro ogni altro modello).
- **La scoperta è reale.** Un campione è di classe 1 se NDVI < 0.5, WSI > 0.5 o CCI < 0.4. I modelli non conoscono questa regola, eppure si basano proprio su questi tre indici e ignorano SRI e LFI.
- **Le coltivazioni non sono reali.** Tutti i valori sono inventati, quindi i risultati non dicono nulla su un campo vero. Inoltre la regola è fatta di soglie, la forma più adatta al Random Forest: con dati misurati la classifica cambia, come mostra la prova qui sotto.

## Prova su campi veri

![Satellite, colture dichiarate e risposte dei sei modelli](results/4_real_fields.png)

Domanda: in questo campo ci sono patate? La zona è il Noordoostpolder, nei Paesi Bassi, fotografata dal satellite Sentinel-2 il 12 giugno 2025. La risposta giusta è la coltura dichiarata dall'agricoltore. I modelli ricevono solo cinque indici misurati per ogni campo: NDVI (vegetazione), MSI (stress idrico), CIre (clorofilla), BSI (suolo nudo) e NIR (densità delle foglie).

| Modello | Accuratezza | Campi di patate trovati |
| --- | --- | --- |
| Neural Network | 96.5% ± 2.3 | 96% |
| QDA | 95.7% ± 2.3 | 96% |
| Random Forest | 95.5% ± 2.3 | 93% |
| SVM | 92.2% ± 3.6 | 90% |
| FLDA | 88.0% ± 4.2 | 83% |
| Logistic Regression | 87.2% ± 3.7 | 79% |

Rispondendo sempre "niente patate" si ottiene il 70.9%. Il ± indica quanto cambia l'accuratezza tra le 12 zone.

- **Funziona su campi veri:** la rete neurale riconosce correttamente 96 campi su 100 in zone mai viste.
- **La classifica cambia:** qui Neural Network, QDA e Random Forest sono alla pari, perché le differenze tra loro possono essere un caso. SVM, FLDA e Logistic Regression sono invece peggiori (p < 0.001 contro la rete neurale).
- **Non vale ovunque:** è una sola zona, un solo giorno e una sola coltura. Per un altro posto o un altro anno serve una nuova prova.

![La mappa interattiva nella pagina](results/real_fields_page.png)

Nella pagina `web/index.html` si può scegliere il modello e, passando sopra un campo, vedere coltura dichiarata, risposta e indici. La mappa della rete neurale si può esplorare in [`results/4_map.geojson`](results/4_map.geojson): GitHub la mostra su una mappa vera, con gli errori in rosso.

Dati: campi e colture dal [registro BRP 2025](https://api.pdok.nl/rvo/gewaspercelen/ogc/v1) di RVO, tramite PDOK (pubblico dominio); immagine con dati Copernicus Sentinel 2025 modificati. `data/prepare_fields.py` li scarica e ricrea `data/fields.geojson` (richiede anche `pip install rasterio pillow`).

## Addestramento dal vivo

![I sei modelli durante l'addestramento](results/training.png)

La pagina `web/index.html` addestra i sei modelli nel browser e mostra a ogni passo cosa hanno imparato. La scheda **Real fields** contiene la mappa interattiva dei campi veri. È [online](https://amrierscuo.github.io/ML/), ma si apre anche con un doppio clic e funziona offline. I modelli sono riscritti in JavaScript, quindi i numeri sono vicini a quelli di scikit-learn ma non identici.

## Esecuzione

```
pip install "scikit-learn<1.11" pandas seaborn
python 1_Comparative_Performance_Analysis_of_Various_Machine_Learning_Models_on_Synthetic_Agricultural_Data.py
```

I grafici si aprono uno alla volta: chiudere la finestra per continuare. Gli script 2, 3 e 4 salvano grafici e tabelle in `results`; gli script 3 e 4 aggiornano anche i risultati della pagina.

Se desideri contribuire a questo repository, sentiti libero di fare fork, modifiche e pull request. Ogni contributo è benvenuto!
