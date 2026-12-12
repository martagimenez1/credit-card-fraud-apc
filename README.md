# Detecció de frau en targetes de crèdit

Cas Kaggle d'Aprenentatge Computacional (APC 2026).

## Pregunta
Podem detectar quines transaccions amb targeta de crèdit són fraudulentes, i amb quin compromís entre falsos positius i falsos negatius?

## Base de dades
**Credit Card Fraud Detection** (Kaggle, mlg-ulb): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- Tasca: classificació binària. Atribut a predir (`target`): `Class` (`1` = frau, `0` = transacció legítima).
- Transaccions amb targeta de crèdit de titulars europeus durant dos dies de setembre de 2013.
- Atributs: `Time` (segons des de la primera transacció), `Amount` (import) i `V1`–`V28` (components principals PCA anonimitzats per confidencialitat).
- Classes molt desbalancejades: el frau representa una fracció molt petita de les transaccions (~0,17% en el conjunt de dades).

## Mètode
- **Neteja i partició**: eliminació de duplicats exactes abans de partir per evitar *data leakage* i partició **temporal** (80% més antic = `train`, 20% més recent = `test`). `Time` no s'utilitza com a predictor.
- **Mètrica i validació**: mètrica principal **AUPRC** (`average_precision`), amb `DummyClassifier(strategy="prior")` com a *baseline* i validació creuada estratificada (`StratifiedKFold`) només sobre `train`, tot dins d'un `Pipeline` (`log1p` + escalat a `Amount` i escalat a `V1`–`V28`).
- **Models i llindar**: comparació de regressió logística, SVM lineal (`LinearSVC`), Random Forest i `HistGradientBoosting` amb cerca d'hiperparàmetres sobre `train`. El llindar de decisió es tria maximitzant **F2** amb prediccions *out-of-fold* de `train`. El conjunt de `test` s'avalua una sola vegada al final.

## Resultats principals

Després d'eliminar **1.081 duplicats exactes**, queden **283.726** transaccions i no s'han trobat valors perduts. El conjunt `train` conté **226.980** files (**399 fraus**, 0,176%) i el `test` temporal **56.746** (**74 fraus**, 0,130%).

La comparació en validació creuada sobre `train` dona:

| Model | AUPRC mitjana ± desviació | AUC-ROC mitjana |
|---|---:|---:|
| Random Forest | **0,8342 ± 0,0282** | 0,9549 |
| HistGradientBoosting | 0,7579 ± 0,0449 | 0,9594 |
| Regressió logística | 0,7324 ± 0,0373 | 0,9713 |
| SVM lineal | 0,7012 ± 0,0317 | 0,9720 |

El model final és **Random Forest**, seleccionat per obtenir la millor AUPRC mitjana en validació creuada abans de consultar el `test`. Els hiperparàmetres seleccionats són `n_estimators=200`, `max_depth=None`, `max_samples=0.3` i `min_samples_leaf=1`. El llindar **0,105** es va triar maximitzant F2 sobre prediccions *out-of-fold* de `train`.

Al `test` temporal, el model obté **AUPRC 0,8139** (prevalença de referència 0,0013) i **AUC-ROC 0,9566**. Amb el llindar 0,105, la precisió és **0,829**, el *recall* **0,784** i **F2 0,792**: detecta **58 dels 74 fraus**, en deixa passar **16** i genera **12 falses alarmes**. La matriu de confusió (files: classe real; columnes: predicció) és `[[56660, 12], [16, 58]]`.

Les figures principals generades en executar els *notebooks* es desen a `reports/figures/` (`01_target_distribution.png` a `08_errors_by_amount.png`), destacant `06_model_comparison.png`, `07_test_results.png` i `08_errors_by_amount.png`. L'anàlisi d'errors per trams d'import suggereix variabilitat en el *recall* segons l'import, però el nombre reduït de fraus per tram fa que les estimacions siguin incertes.

**Cas d'ús:** sistema de triatge i priorització d'alertes de frau en transaccions amb targeta amb llindar `0,105` (maximitzant F2), orientat a capturar la majoria de fraus (*recall* `0,784`, 58/74 al `test`) amb un nombre contingut de falses alarmes (12 casos; precisió `0,829`) per derivar operacions sospitoses a revisió o verificació addicional.

**Limitacions i millores possibles:** les dades corresponen només a dos dies de setembre de 2013 i els atributs `V1`–`V28` estan anonimitzats mitjançant PCA. Com a millores, caldria emprar validació creuada temporal/cronològica en lloc d'estratificada aleatòria, incorporar costos econòmics reals (incloent-hi l'import de cada transacció) en l'ajust del llindar o del model i disposar d'una finestra temporal més àmplia amb variables no anonimitzades per avaluar millor l'estabilitat i interpretar els errors. El `test` temporal s'ha mantingut separat de les decisions de modelatge i s'ha utilitzat una sola vegada.

## Com executar el projecte

1. Instal·la les dependències indicades a `requirements.txt` en el teu entorn de Python.
2. Executa d'extrem a extrem `notebooks/01_exploration.ipynb` i, a continuació, `notebooks/02_models.ipynb` (la llavor aleatòria `SEED = 42` està fixada a `src/config.py`).

La primera cel·la de `01_exploration.ipynb` descarrega automàticament `creditcard.csv` de Kaggle i el desa a `data/creditcard.csv`. Cal connexió a internet; les execucions següents reutilitzen el fitxer que ja s'ha baixat. Durant les operacions llargues, els missatges de progrés s'actualitzen i s'esborren en acabar cada cel·la; queden visibles els resultats finals, les taules i les figures.

## Estructura
```text
projecte-ml/
|-- data/                    # creditcard.csv (no es puja a GitHub)
|-- notebooks/
|   |-- 01_exploration.ipynb   # atributs, valors perduts, target, correlacions
|   `-- 02_models.ipynb        # baseline, models, CV, hiperparàmetres, test, errors i cas d'ús
|-- src/
|   |-- config.py              # seed, rutes, paràmetres de partició
|   `-- utils.py               # càrrega, partició temporal, desar figures
|-- reports/figures/
|-- requirements.txt
`-- README.md

## Equip
- Marta Giménez
- Eric Nogues

## Ús d'eines d'IA

S'ha utilitzat Copilot com a suport per redactar.
