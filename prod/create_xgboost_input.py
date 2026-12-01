import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import datetime, timedelta
import time

import pandas as pd
import numpy as np
import duckdb

import openmeteo_requests
import requests_cache
from retry_requests import retry

# ========================================================
# Import des données brutes
# ========================================================

BASE_DIR = Path(__file__).resolve().parent

# Incendies
# Granularité : [Commune (code INSEE), Date heure]
df_incendies = pd.read_csv(f"{BASE_DIR}/data/incendies/SDIS - Incendies - Données brutes par commune - Raw.csv")
df_incendies = df_incendies[["Code INSEE","Date de première alerte","Surface parcourue (m2)"]]

# Communes INSEE
# Granularité : Commune (code INSEE)
df_communes = pd.read_csv(f"{BASE_DIR}/data/communes_code_insee/communes_code_insee.csv")
df_communes = df_communes[["code_insee","nom_standard","dep_code","dep_nom","reg_code","reg_nom","population","densite","latitude_centre","longitude_centre","academie_nom"]]

# Jours fériés
# Granularité : Date (AAAA-MM-JJ)
df_jours_feries = pd.read_csv(f"{BASE_DIR}/data/jours_feries_vacances_scolaires/jours_feries.csv")
df_jours_feries["flag_jours_feries"] = 1
df_jours_feries = df_jours_feries[["date","flag_jours_feries"]]

# Vacances Scolaires
# Granularité : [Académie, Date heure de début, Date heure de fin]
df_vacances_scolaires = pd.read_csv(f"{BASE_DIR}/data/jours_feries_vacances_scolaires/vacances_scolaires.csv")
df_vacances_scolaires = df_vacances_scolaires[["Académies","Date de début","Date de fin","Description","annee_scolaire"]]

# Conditions territoriales
# Granularité : [Commune (code INSEE), Année]
df_territoires = pd.read_csv(f"{BASE_DIR}/data/corine_land/occupation_des_sols_1990_2018.csv",sep=";")
df_territoires = df_territoires.loc[3:,["Code Insee de la commune","Millésime","Base de données      label","Superficie du poste 1 - Territoires artificialisés (en ha)","Superficie du poste 2 - Territoires agricoles (en ha)","Superficie du poste 3 - Forêts et milieux semi-naturels (en ha)"]]

# ========================================================
# Traitement des données brutes
# ========================================================

# Incendies
df_incendies.rename(columns={"Code INSEE":"code_insee","Date de première alerte":"date_alerte","Surface parcourue (m2)":"surface_parcourue_m2"},inplace=True)
df_incendies["code_insee"] = df_incendies["code_insee"].apply(str).str.pad(5,fillchar="0")
df_incendies["date_alerte"] = pd.to_datetime(df_incendies["date_alerte"]).dt.tz_localize("Europe/Berlin").dt.normalize()
df_incendies = df_incendies.groupby(["code_insee","date_alerte"])["surface_parcourue_m2"].sum().reset_index()

# Communes INSEE
df_communes.rename(columns={"nom_standard":"commune_nom","dep_code":"departement_code","dep_nom":"departement_nom","reg_code":"region_code","reg_nom":"region_nom"},inplace=True)
df_communes["code_insee"] = df_communes["code_insee"].apply(str).str.pad(5,fillchar="0")

# Jours fériés
df_jours_feries["date"] = pd.to_datetime(df_jours_feries["date"]).dt.tz_localize("Europe/Berlin").dt.normalize()

# Vacances Scolaires
df_vacances_scolaires.rename(columns={"Académies":"academie_nom","Date de début":"date_debut","Date de fin":"date_fin"},inplace=True)
df_vacances_scolaires["date_debut"] = (pd.to_datetime(df_vacances_scolaires["date_debut"])
                                        .dt.tz_convert("Europe/Berlin")
                                        .dt.normalize() + pd.Timedelta(days=1))
df_vacances_scolaires["date_fin"] = (pd.to_datetime(df_vacances_scolaires["date_fin"])
                                        .dt.tz_convert("Europe/Berlin")
                                        .dt.normalize())

df_vacances_scolaires = df_vacances_scolaires.drop_duplicates(
    subset=["academie_nom", "annee_scolaire", "Description"], keep="first"
).drop(columns=["Description", "annee_scolaire"])

# Conditions territoriales
df_territoires.rename(columns={"Code Insee de la commune":"code_insee","Millésime":"annee","Base de données      label":"label","Superficie du poste 1 - Territoires artificialisés (en ha)":"TAF","Superficie du poste 2 - Territoires agricoles (en ha)":"TAG","Superficie du poste 3 - Forêts et milieux semi-naturels (en ha)":"FMN"},inplace=True)
df_territoires["code_insee"] = df_territoires["code_insee"].apply(str).str.pad(5,fillchar="0")
df_territoires["annee"] = df_territoires["annee"].apply(int)

df_territoires["is_revisee"] = df_territoires["label"].str.contains("révisée")

df_territoires = df_territoires.sort_values(
    by=["code_insee", "annee", "is_revisee"],
    ascending=[True, True, False],
)

df_territoires = df_territoires.drop_duplicates(
    subset=["code_insee", "annee"], keep="first"
).drop(columns=["is_revisee"])

# ========================================================
# Fusions, Transformations et Appel API
# ========================================================

# --------------------------------------------------------
# Fonctions
# --------------------------------------------------------

def merge_spine_dim_tables(df_spine, df_jours_feries, df_vacances_scolaires, df_territoires):

    query = """
        WITH df_spine_merged_tmp_cte AS (
            SELECT 
                s.date
                , s.code_insee
                , s.commune_nom
                , s.index
                , s.departement_code
                , s.departement_nom
                , s.region_code
                , s.region_nom
                , s.population
                , s.densite
                , s.latitude_centre
                , s.longitude_centre
                , CASE WHEN f.flag_jours_feries is not null THEN 1 ELSE 0 END AS flag_jours_feries
                , CASE WHEN v.academie_nom is not null THEN 1 ELSE 0 END AS flag_vacances_scolaire
                , CASE WHEN YEAR(s.date) < 2018 THEN 2012 ELSE 2018 END AS cle_jointure_territoires_annee_tmp
            FROM df_spine s
                LEFT JOIN df_jours_feries f ON s.date = f.date
                LEFT JOIN df_vacances_scolaires v ON s.academie_nom = v.academie_nom AND s.date >= v.date_debut AND s.date <= v.date_fin)
        
        SELECT 
            s.*
            , t.TAF
            , t.TAG
            , t.FMN
            , t.annee
        FROM df_spine_merged_tmp_cte s
            LEFT JOIN df_territoires t ON s.code_insee = t.code_insee AND s.cle_jointure_territoires_annee_tmp = t.annee
    """

    df_spine_merged_tmp = duckdb.query(query).to_df()
    df_spine_merged_tmp = df_spine_merged_tmp.drop(columns=["cle_jointure_territoires_annee_tmp"])

    df_spine_merged_tmp["date"] = pd.to_datetime(df_spine_merged_tmp["date"]).dt.date.apply(str)
    df_spine_merged_tmp["departement_code"] = df_spine_merged_tmp["departement_code"].apply(int)

    conversions = {'TAF': float, 'TAG': float, 'FMN': float}
    df_spine_merged_tmp = df_spine_merged_tmp.astype(conversions)

    return df_spine_merged_tmp

def mesures_calculees(df) : 
    # Jour de la semaine
    # Lundi = 0 et Dimanche = 6
    df["jour_semaine"] = pd.to_datetime(df["date"]).dt.weekday

    print("- Jour de la semaine : ok")

    # Est ce le weekend ?
    df["flag_weekend"] = ((df["jour_semaine"] == 5) 
                            |(df["jour_semaine"] == 6)).apply(int)

    print("- Weekend : ok")

    # Encodage cyclique des jours de l'année
    # jour_sin = sin(2π*x/366), x correspond à l'index du jour dans l'année civile donc x ∈ {1,..,366}
    # jour_cos = cos(2π*x/366), x correspond à l'index du jour dans l'année civile donc x ∈ {1,..,366}
    # L'objectif principal est de rapprocher les dates qui doivent l'être comme le 31 décembre et le 1 janvier par exemple.
    df["jour_sin"] = np.sin(2*np.pi*pd.to_datetime(df["date"]).dt.dayofyear/366)
    df["jour_cos"] = np.cos(2*np.pi*pd.to_datetime(df["date"]).dt.dayofyear/366)

    # Encodage cyclique des jours de la semaine
    # jour_semaine_sin = sin(2π*x/6), x correspond à l'index du jour de la semaine donc x ∈ {0,..,6}
    # jour_semaine_cos = cos(2π*x/6), x correspond à l'index du jour de la semaine donc x ∈ {0,..,6}
    # L'objectif principal est de rapprocher les jours de la semaine qui doivent l'être comme le dimanche et le lundi.
    df["jour_semaine_sin"] = np.sin(2*np.pi*df["jour_semaine"]/6)
    df["jour_semaine_cos"] = np.cos(2*np.pi*df["jour_semaine"]/6)

    print("- Encodage cyclique : ok")

    # Indicateurs territoriaux
    # TAF = Territoires artificialisés
    # TAG = Territoires agricoles
    # FMN =  Forêts et milieux semi-naturels
    # prop_surface_artificielle = Proportion de la surface artificialisée dans la commune
    # prop_surface_foret = Proportion de la forêt et du milieu naturel dans la commune
    # prop_surface_agricole = Proportion de la surface agricole dans la commune
    df["surface_totale_ha"] = df["TAF"]+df["TAG"]+df["FMN"]
    df["prop_surface_artificielle"] = df["TAF"] / df["surface_totale_ha"]
    df["prop_surface_foret"] = df["FMN"] / df["surface_totale_ha"]
    df["prop_surface_agricole"] = df["TAG"] / df["surface_totale_ha"]

    print("- Indicateurs territoriaux : ok")

    # Indicateurs historique incendies
    # surface_parcourue_m2_L5Y = Calcul de la surface parcourue par le feu sur les 5 dernière années dans la commune
    # nb_incendies_L5Y = Calcul le nombre d'incendies les 5 dernière années dans la commune
    df['date'] = pd.to_datetime(df['date'])
    df['code_insee'] = df['code_insee'].astype(str).str.split('.').str[0].str.zfill(5)
    df_incendies["date"] = df_incendies["date_alerte"].dt.normalize()

    df_incendies_surface = (df_incendies.groupby(["code_insee", "date"])["surface_parcourue_m2"].sum().reset_index()
                                       .rename(columns={'date': 'date_incendie'}))
    df_incendies_surface['date_incendie'] = pd.to_datetime(df_incendies_surface['date_incendie'])
    df_incendies_surface['code_insee'] = df_incendies_surface['code_insee'].astype(str).str.split('.').str[0].str.zfill(5)

    df_subset = df[['code_insee', 'date']].drop_duplicates()

    merged = pd.merge(df_subset,df_incendies_surface,on='code_insee',suffixes=('', '_incendie'))
    condition_dates = (
        (merged['date'] > merged['date_incendie']) & 
        (merged['date_incendie'] >= merged['date'] - pd.DateOffset(years=5))
    )
    df_filtered = merged[condition_dates]

    df_incendies_L5Y = df_filtered.groupby(['code_insee', 'date']).agg(
        surface_parcourue_m2_L5Y=('surface_parcourue_m2', 'sum'),
        nb_incendies_L5Y=('surface_parcourue_m2', 'count')  # Compte le nombre d'incendies
    ).reset_index()

    df = pd.merge(
        df, 
        df_incendies_L5Y, 
        on=['code_insee', 'date'], 
        how='left'
    )

    df['surface_parcourue_m2_L5Y'] = df['surface_parcourue_m2_L5Y'].fillna(0)
    df['nb_incendies_L5Y'] = df['nb_incendies_L5Y'].fillna(0).astype(int)

    print("- Indicateurs historique : ok")

    df = df.sort_values(by=['code_insee', 'date']).reset_index(drop=True)
    grouped = df.groupby('code_insee')

    # Température moyenne pondérée sur 3 jours glissants
    temp_j0 = df['TX']
    temp_j1 = grouped['TX'].shift(1).fillna(temp_j0)
    temp_j2 = grouped['TX'].shift(2).fillna(temp_j1)
    df['temp_ponderee_3j'] = (0.6 * temp_j0) + (0.3 * temp_j1) + (0.1 * temp_j2)

    # Pluie cumulative dépréciée sur 5 jours glissants
    rain_j0 = df['RR']
    rain_j1 = grouped['RR'].shift(1).fillna(0)
    rain_j2 = grouped['RR'].shift(2).fillna(0)
    rain_j3 = grouped['RR'].shift(3).fillna(0)
    rain_j4 = grouped['RR'].shift(4).fillna(0)

    df['pluie_depreciee_5j'] = (
        (rain_j0 * 1.0) +
        (rain_j1 * 0.8) +
        (rain_j2 * 0.6) +
        (rain_j3 * 0.4) +
        (rain_j4 * 0.2)
    )

    print("- Indicateurs météorologiques : ok")

    return df

def open_meteo_api_call(liste_latitudes, liste_longitudes, liste_indices, fichier_open_meteo_data):
    # Setup the Open-Meteo API client with cache and retry on error
    cache_session = requests_cache.CachedSession('.cache', expire_after = 3600)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)

    # Make sure all required weather variables are listed here
    # The order of variables in hourly or daily is important to assign them correctly below
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": liste_latitudes,
        "longitude": liste_longitudes,
        "daily": ["wind_speed_10m_max"
                , "wind_gusts_10m_max"
                , "temperature_2m_mean"
                , "temperature_2m_max"
                , "relative_humidity_2m_mean"
                , "relative_humidity_2m_min"
                , "rain_sum"],
        "timezone": ["Europe/Berlin"]*len(liste_latitudes),
        "past_days": 7,
        "forecast_days": 7,
    }
    responses = openmeteo.weather_api(url, params = params)

    for i, response in enumerate(responses):
        # Process daily data. The order of variables needs to be the same as requested.
        daily = response.Daily()
        daily_wind_speed_10m_max = daily.Variables(0).ValuesAsNumpy()
        daily_wind_gusts_10m_max = daily.Variables(1).ValuesAsNumpy()
        daily_temperature_2m_mean = daily.Variables(2).ValuesAsNumpy()
        daily_temperature_2m_max = daily.Variables(3).ValuesAsNumpy()
        daily_relative_humidity_2m_mean = daily.Variables(4).ValuesAsNumpy()
        daily_relative_humidity_2m_min = daily.Variables(5).ValuesAsNumpy()
        daily_rain_sum = daily.Variables(6).ValuesAsNumpy()

        daily_data = {
        "date": pd.date_range(
            start = (pd.to_datetime(daily.Time(), unit="s", utc=True)
                    .tz_convert("Europe/Berlin")),
            end = (pd.to_datetime(daily.TimeEnd(), unit="s", utc=True)
                    .tz_convert("Europe/Berlin")),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left"
        )}
        
        daily_data["index"] = liste_indices[i]
        daily_data["latitude"] = response.Latitude()
        daily_data["longitude"] = response.Longitude()
        daily_data["wind_speed_10m_max"] = daily_wind_speed_10m_max
        daily_data["wind_gusts_10m_max"] = daily_wind_gusts_10m_max
        daily_data["temperature_2m_mean"] = daily_temperature_2m_mean
        daily_data["temperature_2m_max"] = daily_temperature_2m_max
        daily_data["relative_humidity_2m_mean"] = daily_relative_humidity_2m_mean
        daily_data["relative_humidity_2m_min"] = daily_relative_humidity_2m_min
        daily_data["rain_sum"] = daily_rain_sum

        daily_dataframe = pd.DataFrame(data = daily_data)
        daily_dataframe.to_csv(
                fichier_open_meteo_data
                ,mode="a"
                ,header=False if fichier_open_meteo_data.exists() else True
                ,index=False)

def merge_spine_open_meteo(df_spine_merged_tmp, df_open_meteo_data):
    query = """
        SELECT 
            s.*
            , m.*
        FROM df_spine_merged_tmp s
            LEFT JOIN df_open_meteo_data m ON s.date = m.date AND s.index = m.index
    """

    df_spine_all = duckdb.query(query).to_df()

    return df_spine_all

# --------------------------------------------------------
# Appel API Open Meteo
# --------------------------------------------------------

# Region sur laquelle on souhaite entraîner le modèle
# Exécuter df_communes[["region","region_code"]].drop_duplicates() pour voir les ids
id_region_focus = 93
df_communes_region = df_communes[df_communes["region_code"]==id_region_focus].reset_index(drop=True)
df_communes_region["index"] = df_communes_region.index

## Notes : La limite de l'offre gratuite de open-meteo est de 10000 requêtes par jour maximum donc : taille_du_groupe x nombre_de_groupes <= 10000.
## Même si théoriquement, nous devrions pouvoir envoyer les 10000 communes en une seule requête, en pratique cela ne fonctionne pas.
## D'où l'itération sur les groupes de requêtes.
premiere_date = datetime.now().date() - timedelta(days=7)
derniere_date = datetime.now().date() + timedelta(days=6)
fichier_open_meteo_data = Path(f"{BASE_DIR}/data/open_meteo/open_meteo_request_sdis_{premiere_date}_{derniere_date}.csv")

# Nombre de communes envoyées simultanément à l'API open-meteo
taille_du_groupe = 100
# Nombre de groupes à envoyer durant l'exécution de la boucle for
nombre_de_groupes = 10
for g in range(nombre_de_groupes):
    if g%5 == 0 and g != 0:
        time.sleep(60)
    else:
        # Chargement du fichier csv pour récupérer le dernier index traité et découper les prochains appels API à partir de cet index
        if fichier_open_meteo_data.exists() : 
            open_meteo_request_sdis_df = pd.read_csv(fichier_open_meteo_data)
            max_index = open_meteo_request_sdis_df["index"].max()
        else :
            max_index = -1

        df_communes_groupe = df_communes_region[df_communes_region["index"].isin(i for i in range(max_index+1,max_index+1+taille_du_groupe))]
        liste_latitudes = df_communes_groupe["latitude_centre"]
        liste_longitudes = df_communes_groupe["longitude_centre"]
        liste_indices = df_communes_groupe["index"].to_list()

        if len(df_communes_groupe)>0:
            open_meteo_api_call(liste_latitudes, liste_longitudes, liste_indices, fichier_open_meteo_data)
        else:
            break

# --------------------------------------------------------
# Construction de l'input de XGBoost
# --------------------------------------------------------

df_date_range_preds = pd.DataFrame(pd.date_range(start=premiere_date,end=derniere_date,freq="D"),columns=["date"])
df_spine = df_date_range_preds.merge(df_communes_region,how="cross")
df_spine["date"] = pd.to_datetime(df_spine["date"]).dt.tz_localize("Europe/Berlin").dt.normalize()

df_merge_spine_dim_tables = merge_spine_dim_tables(df_spine, df_jours_feries, df_vacances_scolaires, df_territoires)
df_merge_spine_dim_tables["date"] = pd.to_datetime(df_merge_spine_dim_tables["date"]).dt.tz_localize("Europe/Berlin").dt.normalize()
df_open_meteo_data = pd.read_csv(fichier_open_meteo_data)

df_spine_all = merge_spine_open_meteo(df_merge_spine_dim_tables, df_open_meteo_data)
df_spine_all.rename(columns={"wind_speed_10m_max":"FFM"
                             , "wind_gusts_10m_max":"FXI"
                             , "temperature_2m_mean":"TM"
                             , "temperature_2m_max":"TX"
                             , "relative_humidity_2m_mean":"UM"
                             , "relative_humidity_2m_min":"UN"
                             , "rain_sum":"RR"},inplace=True)
df_X = mesures_calculees(df_spine_all)

set_features = [ 'date','code_insee','commune_nom','departement_code','departement_nom','region_code','region_nom'
                , 'population', 'densite'
                , 'jour_sin', 'jour_cos', 'jour_semaine_sin','jour_semaine_cos', 'flag_weekend', 'flag_jours_feries','flag_vacances_scolaire'
                , 'surface_totale_ha', 'TAF', 'TAG', 'FMN','prop_surface_artificielle', 'prop_surface_foret','prop_surface_agricole'
                , 'FFM', 'FXI', 'TM', 'TX', 'UM', 'UN', 'RR', 'temp_ponderee_3j', 'pluie_depreciee_5j'
                , 'surface_parcourue_m2_L5Y','nb_incendies_L5Y']

df_X = df_X[set_features]
df_X.to_csv(f"{BASE_DIR}/model/input/xgboost_input.csv",index=False)