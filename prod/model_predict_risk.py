
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Production : prédiction du niveau de risque incendie.

Le script :
    1. charge le modèle XGBoost final déjà entraîné ;
    2. charge les seuils Faible / Élevée / Très élevée / Extrême ;
    3. lit un fichier CSV contenant les observations (commune, jour) ;
    4. vérifie que toutes les features attendues sont présentes ;
    5. calcule le score de risque ;
    6. attribue un niveau de risque ;
    7. sauvegarde les résultats.

IMPORTANT :
    - aucun entraînement n'est effectué ici ;
    - aucun hyperparamètre n'est modifié ;
    - les seuils doivent provenir du processus de validation OOF ;
    - les variables dérivées (jour_sin, temp_ponderee_3j, etc.) doivent
      avoir été calculées avec exactement la même logique qu'à l'entraînement.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent

# IMPORTANT :
# Cette liste doit rester STRICTEMENT identique à celle utilisée
# pour entraîner final_model.
FEATURES = [
    "population",
    "densite",
    "jour_sin",
    "jour_cos",
    "jour_semaine_sin",
    "jour_semaine_cos",
    "flag_weekend",
    "flag_jours_feries",
    "flag_vacances_scolaire",
    "surface_totale_ha",
    "TAF",
    "TAG",
    "FMN",
    "prop_surface_artificielle",
    "prop_surface_foret",
    "prop_surface_agricole",
    "FFM",
    "FXI",
    "TM",
    "TX",
    "UM",
    "UN",
    "RR",
    "temp_ponderee_3j",
    "pluie_depreciee_5j",
    "surface_parcourue_m2_L5Y",
    "nb_incendies_L5Y",
]

# ============================================================
# CHARGEMENT
# ============================================================

def load_model(model_file: Path) -> xgb.XGBClassifier:
    if not model_file.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_file}"
        )

    model = xgb.XGBClassifier()
    model.load_model(model_file)

    return model

def load_thresholds(threshold_file: Path):
    if not threshold_file.exists():
        raise FileNotFoundError(
            f"Fichier de seuils introuvable : {threshold_file}"
        )

    thresholds = pd.read_csv(threshold_file)

    required_columns = {"niveau","score_min","score_max",}
    missing = required_columns - set(thresholds.columns)
    if missing:
        raise ValueError(
            f"Colonnes manquantes dans le fichier de seuils : {sorted(missing)}"
        )

    thresholds = thresholds.sort_values("score_min").reset_index(drop=True)
    expected_levels = ["Faible","Élevée","Très élevée","Extrême"]
    if thresholds["niveau"].tolist() != expected_levels:
        raise ValueError(
            "L'ordre des niveaux dans le fichier de seuils est inattendu."
        )

    # Les seuils sont :
    #   Faible       : score < threshold_1
    #   Élevée       : threshold_1 <= score < threshold_2
    #   Très élevée  : threshold_2 <= score < threshold_3
    #   Extrême      : score >= threshold_3

    threshold_1 = float(thresholds.loc[0, "score_max"])
    threshold_2 = float(thresholds.loc[1, "score_max"])
    threshold_3 = float(thresholds.loc[2, "score_max"])

    return threshold_1, threshold_2, threshold_3, thresholds

# ============================================================
# VALIDATION DES FEATURES
# ============================================================

def validate_features(df: pd.DataFrame):
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(
            "Features manquantes : "
            + ", ".join(missing)
        )

    non_numeric = df[FEATURES].select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(
            "Features non numériques : "
            + ", ".join(non_numeric)
        )

# ============================================================
# PRÉDICTION
# ============================================================

def predict_risk(
    df: pd.DataFrame,
    model: xgb.XGBClassifier,
    threshold_1: float,
    threshold_2: float,
    threshold_3: float,
) -> pd.DataFrame:

    validate_features(df)

    X = df[FEATURES].copy()

    # Vérification des valeurs manquantes
    missing_values = X.isna().sum()
    missing_values = missing_values[missing_values > 0]
    if len(missing_values) > 0:
        details = {col: int(value) for col, value in missing_values.items()}

        raise ValueError(
            f"Valeurs manquantes détectées dans les features : {details}"
        )

    scores = model.predict_proba(X)[:, 1]

    levels = np.select(
        [
            scores < threshold_1,
            scores < threshold_2,
            scores < threshold_3,
        ],
        [
            "Faible",
            "Élevée",
            "Très élevée",
        ],
        default="Extrême",
    )

    result = df.copy()

    result["score_risque"] = scores*100
    result["niveau_risque"] = levels
    result["risque_faible"] = (levels == "Faible").astype(int)
    result["risque_eleve"] = (levels == "Élevée").astype(int)
    result["risque_tres_eleve"] = (levels == "Très élevée").astype(int)
    result["risque_extreme"] = (levels == "Extrême").astype(int)

    return result

# ============================================================
# MAIN
# ============================================================

def main():
    model_file = Path(f"{BASE_DIR}/model/xgboost_final.json")
    threshold_file = Path(f"{BASE_DIR}/model/risk_thresholds.csv")
    input_file = Path(f"{BASE_DIR}/model/input/xgboost_input.csv")
    output_file = Path(f"{BASE_DIR}/model/output/xgboost_output.csv")

    print("=" * 70)
    print("PRÉDICTION DU RISQUE INCENDIE")
    print("=" * 70)

    # --------------------------------------------------------
    # Chargement
    # --------------------------------------------------------

    if not input_file.exists():
        raise FileNotFoundError(
            f"Fichier d'entrée introuvable : {input_file}"
        )

    print(f"Input      : {input_file}")
    print(f"Modèle     : {model_file}")
    print(f"Seuils     : {threshold_file}")

    df = pd.read_csv(input_file)

    print(f"Observations : {len(df):,}")

    model = load_model(model_file)

    threshold_1, threshold_2, threshold_3, thresholds = (
        load_thresholds(threshold_file)
    )

    print("\nSeuils utilisés :")
    print(f"  Faible       < {threshold_1:.8f}")
    print(f"  Élevée       < {threshold_2:.8f}")
    print(f"  Très élevée  < {threshold_3:.8f}")
    print(f"  Extrême      >= {threshold_3:.8f}")

    # --------------------------------------------------------
    # Prédiction
    # --------------------------------------------------------

    result = predict_risk(
        df=df,
        model=model,
        threshold_1=threshold_1,
        threshold_2=threshold_2,
        threshold_3=threshold_3,
    )

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print("\nRépartition des niveaux :")

    distribution = (
        result["niveau_risque"]
        .value_counts()
        .reindex(
            [
                "Faible",
                "Élevée",
                "Très élevée",
                "Extrême",
            ],
            fill_value=0,
        )
    )

    print(distribution)

    print("\nStatistiques du score :")
    print(
        result["score_risque"].describe(
            percentiles=[0.80, 0.95, 0.99]
        )
    )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    output_file.parent.mkdir(parents=True,exist_ok=True)

    result.to_csv(output_file,index=False,
    )

    print("\n" + "=" * 70)
    print("TERMINÉ")
    print("=" * 70)

    print(f"Résultats : {output_file}")

main()