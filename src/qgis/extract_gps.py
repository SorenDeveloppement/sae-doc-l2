import sys
from PIL import Image
from PIL.ExifTags import TAGS
import csv
import os
import json

def print_exif(path: str) -> None:
    with Image.open(path) as img:
        for k, v in img._getexif().items():
            print(TAGS.get(k), v)


def extract_gps_coordinates(path):
    with Image.open(path) as img:
        exif = img.getexif()
        gps = exif.get_ifd(34853)
        if all(cle in gps for cle in (1, 2, 3, 4)):
            return (gps[1],) + gps[2], (gps[3],) + gps[4]
    return None

def convertir_coordonnees(coordonnee):
    direction, degres, minutes, secondes = coordonnee
    resultat = float(degres) + float(minutes) / 60 + float(secondes) / 3600
    if direction == "S" or direction == "W":
        resultat = -resultat
    return resultat

def enregistrer_csv(panneaux):
    with open("panneaux_qgis.csv", "w", newline="", encoding="utf-8") as fichier:
        writer = csv.writer(fichier)
        writer.writerow(["image", "latitude", "longitude", "type"])
        for panneau in panneaux:
            writer.writerow(panneau)

def recuperer_panneaux(dossier_photos, dossier_labels):
    panneaux = []
    for image in os.listdir(dossier_photos):
        if image.lower().endswith((".jpg", ".jpeg", ".png")):
            chemin = os.path.join(dossier_photos, image)
            coordonnees = extract_gps_coordinates(chemin)
            if coordonnees is not None:
                latitude, longitude = coordonnees
                latitude = convertir_coordonnees(latitude)
                longitude = convertir_coordonnees(longitude)
                nom_json = os.path.splitext(image)[0] + ".json"
                chemin_json = os.path.join(dossier_labels, nom_json)
                types = recuperer_types(chemin_json)
                for type_panneau in types:
                    panneaux.append([image, latitude, longitude, type_panneau])
            else:
                print("Pas de GPS :", image)
    return panneaux

def recuperer_types(chemin_json):
    types = []
    if not os.path.exists(chemin_json):
        return ["inconnu"]
    with open(chemin_json, "r", encoding="utf-8") as fichier:
        donnees = json.load(fichier)
        for panneau in donnees["shapes"]:
            label = panneau["label"]
            if label not in types:
                types.append(label)
    if len(types) == 0:
        return ["inconnu"]
    return types

if __name__ == "__main__":
    dossier = os.path.dirname(os.path.abspath(__file__))
    os.chdir(dossier)
    panneaux = recuperer_panneaux("1_Photos_GPS", "2_Photos_Labels")
    enregistrer_csv(panneaux)
    print("Nombre d'entrees :", len(panneaux))
    print("Fichier CSV genere avec succes !")