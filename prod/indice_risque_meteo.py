#!/home/digdash/iods/python/.venv/bin/python3
"""
===============================================================================
 MODULE : Calcul de l'Indice de Risque Météorologique d'Incendie de Forêt (-50 -> 100)
 ENVIRONNEMENT : DigDash / Python 3 (Virtualenv)
 ENTRÉE / SORTIE : Flux STDIN / STDOUT (Format CSV)
===============================================================================

DESCRIPTION :
    Ce script calcule un indice de risque météorologique d'incendie sur une échelle de 0 à 100 
    pour chaque commune et chaque date présentes dans le jeu de données.

    Il s'appuie sur une méthode composite vectorisée intégrant :
    1. Humidité relative minimale du jour (Poids Max = 40 pts)
    2. Vent moyen & Rafales du jour (Poids Max = 35 pts)
    3. Température lissée sur 3 jours [J, J-1, J-2] (Poids Max = 25 pts)
    4. Pénalité pour Pluie effective accumulée sur 5 jours (J à J-4) (Jusqu'à -50 pts)
===============================================================================
"""

import sys
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
BASE_DIR = Path(__file__).resolve().parent

def calculer_indice_dataframe(
    df: pd.DataFrame,
    col_temp_p3j: str,
    col_rain_cd5j: str,
    col_wind: str,
    col_gusts: str,
    col_rh: str
) -> pd.DataFrame:
    """
    Calcule l'indice de risque météorologique d'incendie de manière vectorisée via Pandas.

    Afin de refléter fidèlement le comportement du milieu (sécheresse accumulée
    et réhydratation du sol), la fonction effectue un groupement par commune 
    puis décale la série temporelle (shift/rolling) pour reconstituer l'historique.

    Args:
        df (pd.DataFrame): DataFrame brut contenant les données météorologiques.
        col_temp_p3j (str): Nom de la colonne Température maximale à 2m pondérée sur 3 jours glissants (°C).
        col_rain_cd5j (str): Nom de la colonne de la pluie cumulée et dépréciée sur 5 jours glissants (mm).
        col_wind (str): Nom de la colonne Vitesse maximale du vent à 10m (km/h).
        col_rh (str): Nom de la colonne Humidité relative minimale à 2m (%).
        col_gusts (str): Nom de la colonne Rafales maximales de vent à 10m (km/h).

    Returns:
        pd.DataFrame: DataFrame enrichi avec la colonne 'indice_risque_incendie' (int 0-100).
    """

    # -------------------------------------------------------------------------
    # A. Calcul des Sous-Scores
    # -------------------------------------------------------------------------

    # 1. TEMPÉRATURE LISSÉE SUR 3 JOURS (Max = 25 pts)
    # Formule : 60% Jour J + 30% Jour J-1 + 10% Jour J-2
    # Bornes  : 0 pt si <= 15°C | 25 pts si >= 35°C
    s_temp = np.clip(25.0 * (df[col_temp_p3j] - 15.0) / 20.0, 0.0, 25.0)
    
    # 2. HUMIDITÉ RELATIVE MINIMALE (Max = 40 pts)
    # Formule : Basée sur le potentiel d'assèchement direct de l'air
    # Bornes  : 0 pt si >= 85% | 40 pts si <= 20%
    s_humidity = np.clip(40.0 * (85.0 - df[col_rh]) / 65.0, 0.0, 40.0)

    # 3. VENT MOYEN ET RAFALES (Max = 35 pts)
    # Formule : Combinaison 40% Vent moyen + 60% Rafales
    # Bornes  : 0 pt si <= 5 km/h | 35 pts si >= 35 km/h
    effective_wind = (0.4 * df[col_wind]) + (0.6 * df[col_gusts])
    s_wind = np.clip(35.0 * (effective_wind - 5.0) / 30.0, 0.0, 35.0)

    # 4. PLUIE EFFECTIVE SUR 5 JOURS (Pénalité jusqu'à -50 pts)
    # Formule : Somme pondérée dégressive (J: 1.0, J-1: 0.8, J-2: 0.6, J-3: 0.4, J-4: 0.2)
    # Bornes  : 0 pt de pénalité si 0 mm | -50 pts si >= 20 mm de pluie effective
    p_rain = np.clip(df[col_rain_cd5j] * 2.5, 0.0, 50.0)

    # -------------------------------------------------------------------------
    # B. Score Final et Normalisation
    # -------------------------------------------------------------------------
    df['score_temperature'] = s_temp
    df['score_humidity'] = s_humidity
    df['score_wind_gust'] = s_wind
    df['score_rain'] = p_rain

    score_brut = s_humidity + s_wind + s_temp - p_rain
    df['indice_risque_meteo_incendie'] = np.round(score_brut) # Score entre -50 et 100

    # -------------------------------------------------------------------------
    # C. Signaler les communes à une date donnée, avec un risque météorologique élevé, très élevé ou extrême
    # -------------------------------------------------------------------------
    # df['commune_date_risque_incendie_élevé'] = df['indice_risque_incendie'].between(0,70,inclusive="left").astype(int)
    # df['commune_date_risque_incendie_très_élevé'] = df['indice_risque_incendie'].between(70,90,inclusive="left").astype(int)
    # df['commune_date_risque_incendie_extreme'] = df['indice_risque_incendie'].ge(90).astype(int)

    # conditions = [
    #     df['commune_date_risque_incendie_élevé'] == True,
    #     df['commune_date_risque_incendie_très_élevé'] == True,
    #     df['commune_date_risque_incendie_extreme'] == True,
    # ]

    # choix = ['Élevé','Très élevé','Extrême'] 
    # df['Niveau de risque incendie'] = np.select(conditions, choix, default='Faible')

    # -------------------------------------------------------------------------
    # D. Création des limites et des marqueurs pour les barres de progression
    # -------------------------------------------------------------------------
    df['limite_rel_humidite'] = 100 # Unité : %
    df['limite_temperature_lissee_3j'] = df[col_temp_p3j].max() # Unité : Degré Celcius 
    df['limite_vent'] = df[col_wind].max() # Unité : km/h
    df['limite_rafales'] = df[col_gusts].max() # Unité : km/h
    df['limite_pluie_cum_dépréciée'] = df[col_rain_cd5j].max() # Unité : millimètres

    return df


input_file = Path(f"{BASE_DIR}/model/output/xgboost_output.csv")
output_file = Path(f"{BASE_DIR}/digdash/risque_incendie_datamodel.csv")

df_xgboost_output = pd.read_csv(input_file)

df_xgboost_output_and_meteo_risk = calculer_indice_dataframe(
    df = df_xgboost_output,
    col_temp_p3j = "temp_ponderee_3j",
    col_rain_cd5j = "pluie_depreciee_5j",
    col_wind = "FFM",
    col_gusts = "FXI",
    col_rh = "UN"
)

df_xgboost_output_and_meteo_risk.to_csv(output_file,index=False)