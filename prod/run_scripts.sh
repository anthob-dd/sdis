#!/bin/bash

set -e

cd "$(dirname "$0")"

echo "=== Création de l'input pour le modèle XGBoost ==="
python3 create_xgboost_input.py

echo "=== Inférences de XGBoost  ==="
python3 model_predict_risk.py

echo "=== Calcul de l'indice de risque météorologique ==="
python3 indice_risque_meteo.py

echo "=== Copie des résultats ==="
# sudo cp ./digdash/risque_incendie_datamodel.csv /home/digdash/appdata/default/'Enterprise Server'/ddenterpriseapi/datasources/risque_incendie_datamodel.csv

echo "=== Terminé ==="