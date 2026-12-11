# Detecció de frau en targetes de crèdit

Cas Kaggle d'Aprenentatge Computacional (APC 2026).

## Pregunta
Podem detectar quines transaccions amb targeta de crèdit són fraudulentes, i amb quin compromís entre falsos positius i falsos negatius?

## Base de dades
**Credit Card Fraud Detection** (Kaggle, mlg-ulb): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- Tasca: classificació binària. Target: `Class` (1 = frau, 0 = legítima).
- Transaccions de targetes europees (setembre 2013). Atributs: `Time`, `Amount`, `V1`–`V28` (components PCA anonimitzats).
- Classes molt desbalancejades (el frau és ~0,17% de les files).

## Mètode (resum)
- Partició **temporal** (80% més antic = train, 20% més recent = test); duplicats exactes eliminats abans de partir.
- Mètrica principal: **AUPRC** (average precision). Baseline: `DummyClassifier`.
- Models (cadascun en un `Pipeline` amb `log1p`+escalat): regressió logística, SVM lineal, Random Forest, HistGradientBoosting; cerca d'hiperparàmetres amb CV estratificada només sobre train.
- Llindar triat amb prediccions out-of-fold de train (màx. F2). El test s'usa una sola vegada.

## Resultats principals
_(Completar després d'executar `02_models.ipynb` amb les dades reals: model final, hiperparàmetres, criteri de tria, AUPRC/recall/precisió al test, figura clau `reports/figures/07_test_results.png`.)_

## Estructura
```
projecte-ml/
|-- data/                 # creditcard.csv (no es puja a GitHub, vegeu data/README.md)
|-- notebooks/
|   |-- 01_exploration.ipynb   # atributs, valors perduts, target, correlacions
|   `-- 02_models.ipynb        # baseline, models, CV, hiperparàmetres, test
|-- src/
|   |-- config.py              # seed, rutes, paràmetres de partició
|   `-- utils.py               # càrrega, partició temporal, desar figures
|-- reports/figures/
|-- requirements.txt
`-- README.md
```

## Com executar-ho
```bash
git clone <URL_DEL_REPOSITORI>
cd projecte-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Descarregar creditcard.csv a data/ (vegeu data/README.md)
jupyter notebook   # executar 01_exploration i després 02_models
# Nota: 02_models triga força amb les 284k files (cerca d'hiperparàmetres); redueix n_iter si cal.
```
Seed fixada a `src/config.py` (`SEED = 42`).

## Equip
- _Nom 1_
- _Nom 2 (si escau)_

## Declaració d'ús d'IA
S'ha fet servir Claude (Anthropic) per generar l'esquelet del repositori i el codi inicial dels notebooks i per redactar els textos explicatius; el codi s'ha revisat i provat amb dades sintètiques. _(Ajusta aquesta declaració a l'ús real que n'hagis fet.)_
