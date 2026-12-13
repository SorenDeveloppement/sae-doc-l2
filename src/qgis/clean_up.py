import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

# --- Paramètres ---
FICHIER_ENTREE = "panneaux_qgis.csv"
FICHIER_SORTIE = "panneaux_qgis_cleanedup.csv"
RAYON_M = 5.0
SEPARATEUR = ","

# --- Lecture ---
df = pd.read_csv(FICHIER_ENTREE, sep=SEPARATEUR)
df.columns = ["nom_image", "latitude", "longitude", "type_panneau"]

# --- Conversion lat/lon -> mètres (projection locale) ---
R = 6371000.0  # rayon terrestre en mètres
lat0 = np.radians(df["latitude"].mean())
x = R * np.radians(df["longitude"]) * np.cos(lat0)
y = R * np.radians(df["latitude"])
df["x"], df["y"] = x, y

# --- Dédoublonnage par type de panneau ---
indices_a_garder = []

for type_p, groupe in df.groupby("type_panneau"):
    coords = groupe[["x", "y"]].to_numpy()
    idx = groupe.index.to_numpy()
    arbre = cKDTree(coords)

    elimine = np.zeros(len(groupe), dtype=bool)
    for i in range(len(groupe)):
        if elimine[i]:
            continue
        # voisins dans le rayon (incluant le point lui-même)
        voisins = arbre.query_ball_point(coords[i], r=RAYON_M)
        for j in voisins:
            if j != i:
                elimine[j] = True
    indices_a_garder.extend(idx[~elimine])

resultat = df.loc[sorted(indices_a_garder)].drop(columns=["x", "y"])

# --- Sauvegarde ---
resultat.to_csv(FICHIER_SORTIE, index=False, sep=SEPARATEUR)

print(f"Lignes avant : {len(df)}")
print(f"Lignes après : {len(resultat)}")
print(f"Supprimées   : {len(df) - len(resultat)}")