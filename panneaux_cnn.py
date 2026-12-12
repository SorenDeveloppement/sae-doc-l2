"""
Reconnaissance de panneaux de signalisation européens (peu de données : ~1200 images).

FORMAT DES DONNÉES (annotations de type "labelme")
--------------------------------------------------
Toutes les images et leurs JSON sont dans un même dossier (ou des sous-dossiers) :
    data/IMG_0001.jpg   data/IMG_0001.json   data/IMG_0002.jpg   data/IMG_0002.json ...
Chaque JSON contient :
    - "label"  : la classe du panneau (ex. "limitation_hauteur_3.4m")
    - "points" : les 2 coins d'un rectangle [[x1, y1], [x2, y2]] autour du panneau

PRINCIPE DU PROGRAMME
---------------------
1. Lecture des JSON + découpe de chaque image autour du panneau + redimensionnement
   (96x96) -> tableaux NumPy. Résultat mis en cache (npz) pour ne le faire qu'une fois.
2. Découpage en 3 jeux : entraînement (70 %), validation (15 %), test (15 %).
3. Entraînement d'un CNN (transfer learning MobileNetV2 par défaut, ou CNN "maison").
4. Évaluation sur le jeu de test + matrice de confusion (NumPy).
5. Export du modèle (.keras) + de la liste des classes (.json) pour le recharger plus tard.

UTILISATION
-----------
    python panneaux_cnn.py entrainer --data data                # entraîne et exporte
    python panneaux_cnn.py entrainer --data data --mode scratch # CNN fait maison
    python panneaux_cnn.py predire --image data/IMG_0001.jpg    # recharge le modèle, sans réentraîner
"""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"    # coupe les messages C++ de TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # coupe le message "oneDNN custom operations"

import argparse
import json
from pathlib import Path

import numpy as np
import keras
from keras import layers
from PIL import Image, ImageOps

# --------------------------------------------------------------------------
# PARAMÈTRES GÉNÉRAUX
# --------------------------------------------------------------------------
TAILLE = 96          # les images sont redimensionnées en TAILLE x TAILLE pixels
BATCH = 32           # nombre d'images vues avant chaque mise à jour des poids
GRAINE = 42          # graine aléatoire : les résultats sont reproductibles
PART_VAL = 0.15      # 15 % des images pour la validation (réglage pendant l'entraînement)
PART_TEST = 0.15     # 15 % pour le test final (jamais vu pendant l'entraînement)
MARGE = 0.10         # on garde 10 % de marge autour du rectangle du panneau
EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


# ==========================================================================
# 1. LECTURE DES DONNÉES (images + JSON)
# ==========================================================================
def lire_annotation(chemin_json):
    """Lit un JSON labelme. Renvoie (chemin_image, annotation, objets).

    `objets` est une liste de (classe, (x1, y1, x2, y2)) : un élément par panneau annoté.
    """
    with open(chemin_json, encoding="utf-8") as f:
        ann = json.load(f)

    # On retrouve l'image : d'abord via "imagePath", sinon via le même nom que le JSON
    chemin_image = chemin_json.parent / Path(ann.get("imagePath", "")).name
    if not chemin_image.is_file():
        chemin_image = None
        for ext in EXTENSIONS:
            candidat = chemin_json.with_suffix(ext)
            if candidat.is_file():
                chemin_image = candidat
                break
    if chemin_image is None:
        return None, ann, []

    objets = []
    for forme in ann.get("shapes", []):
        # On ne garde que les rectangles et polygones (un cercle n'a pas la même structure)
        if forme.get("shape_type") not in ("rectangle", "polygon"):
            continue
        pts = np.array(forme["points"], dtype=float)
        x1, y1 = pts.min(axis=0)   # coin haut-gauche (valable même si les points sont dans le désordre)
        x2, y2 = pts.max(axis=0)   # coin bas-droit
        objets.append((forme["label"], (x1, y1, x2, y2)))
    return chemin_image, ann, objets


def ouvrir_image(chemin):
    """Ouvre l'image en RGB, en appliquant l'orientation EXIF des photos de téléphone.

    Les photos de smartphone sont souvent stockées "couchées" avec un drapeau de rotation.
    labelme affiche l'image déjà redressée : il faut faire pareil pour que le rectangle tombe
    au bon endroit.
    """
    return ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")


def mettre_a_l_echelle(boite, img, ann):
    """Adapte les coordonnées du rectangle si l'image a changé de taille depuis l'annotation."""
    w0, h0 = ann.get("imageWidth"), ann.get("imageHeight")
    if not w0 or not h0:
        return boite
    if (img.width, img.height) != (w0, h0):
        print(f"  ! taille différente de l'annotation ({img.width}x{img.height} au lieu de {w0}x{h0})")
    sx, sy = img.width / w0, img.height / h0
    x1, y1, x2, y2 = boite
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def recadrer(img, boite):
    """Découpe un CARRÉ autour du panneau puis le redimensionne en TAILLE x TAILLE.

    On rend le carré plus grand que le rectangle (marge) et on le centre sur le panneau :
    ainsi un panneau rond reste rond (pas d'étirement), et on garde un peu de contexte.
    Si le carré dépasse de l'image, PIL complète avec du noir.
    """
    x1, y1, x2, y2 = boite
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    demi_cote = max(x2 - x1, y2 - y1) / 2 * (1 + 2 * MARGE)
    carre = (cx - demi_cote, cy - demi_cote, cx + demi_cote, cy + demi_cote)
    carre = tuple(int(round(v)) for v in carre)
    return img.crop(carre).resize((TAILLE, TAILLE), Image.LANCZOS)


def construire_dataset(dossier):
    """Parcourt tous les JSON du dossier et fabrique les tableaux NumPy.

    Renvoie :
        X        : (N, TAILLE, TAILLE, 3) uint8  -> les images recadrées
        y        : (N,) int                      -> numéro de classe de chaque panneau
        ids      : (N,) int                      -> numéro de l'image d'origine
        noms     : liste des noms de classes (l'index = le numéro de classe)
        etiq_img : (nb_images,) int              -> classe "principale" de chaque image
                                                    (sert au découpage stratifié)
    """
    fichiers = sorted(Path(dossier).rglob("*.json"))
    if not fichiers:
        raise SystemExit(f"Aucun fichier .json trouvé dans {dossier}")

    images, labels, ids, etiq_img_txt = [], [], [], []
    for chemin_json in fichiers:
        chemin_image, ann, objets = lire_annotation(chemin_json)
        if chemin_image is None or not objets:
            print(f"  (ignoré : {chemin_json.name} - image ou annotation introuvable)")
            continue
        img = ouvrir_image(chemin_image)
        id_image = len(etiq_img_txt)            # numéro de cette image
        etiq_img_txt.append(objets[0][0])
        for label, boite in objets:             # un échantillon par panneau annoté
            boite = mettre_a_l_echelle(boite, img, ann)
            images.append(np.asarray(recadrer(img, boite), dtype=np.uint8))
            labels.append(label)
            ids.append(id_image)
        if len(etiq_img_txt) % 100 == 0:
            print(f"  {len(etiq_img_txt)} images traitées...")

    # Les noms de classes sont triés par ordre alphabétique -> numéros 0, 1, 2, ...
    noms = sorted(set(labels))
    num = {nom: i for i, nom in enumerate(noms)}
    X = np.stack(images)
    y = np.array([num[l] for l in labels], dtype=np.int64)
    etiq_img = np.array([num[l] for l in etiq_img_txt], dtype=np.int64)
    return X, y, np.array(ids), noms, etiq_img


def charger_ou_construire(dossier, cache, reconstruire=False):
    """Lit les images une seule fois (lent : photos de 12 Mpixels), puis réutilise le cache."""
    cache = Path(cache)
    if cache.is_file() and not reconstruire:
        d = np.load(cache)
        if int(d["taille"]) == TAILLE:
            print(f"Cache chargé : {cache}")
            return d["X"], d["y"], d["ids"], list(d["noms"]), d["etiq_img"]
    print("Lecture des images et des annotations (une seule fois)...")
    X, y, ids, noms, etiq_img = construire_dataset(dossier)
    np.savez_compressed(cache, X=X, y=y, ids=ids, noms=np.array(noms),
                        etiq_img=etiq_img, taille=TAILLE)
    return X, y, ids, noms, etiq_img


# ==========================================================================
# 2. DÉCOUPAGE TRAIN / VALIDATION / TEST
# ==========================================================================
def decouper_par_image(etiq_img, rng):
    """Sépare les IMAGES (pas les panneaux) en train / val / test, classe par classe.

    - "Par classe" (stratifié) : chaque panneau est représenté dans chaque jeu.
    - "Par image" : si une photo contient 2 panneaux, ils vont dans le même jeu, sinon le
      modèle serait testé sur une photo qu'il a déjà vue à l'entraînement (fuite de données).
    """
    train, val, test = [], [], []
    for c in np.unique(etiq_img):
        idx = rng.permutation(np.where(etiq_img == c)[0])   # images de la classe c, mélangées
        n = len(idx)
        if n >= 3:
            n_test = max(1, round(PART_TEST * n))
            n_val = max(1, round(PART_VAL * n))
        elif n == 2:
            n_test, n_val = 0, 1
        else:                                                # une seule image : tout en train
            n_test, n_val = 0, 0
        test += list(idx[:n_test])
        val += list(idx[n_test:n_test + n_val])
        train += list(idx[n_test + n_val:])
    return np.array(train), np.array(val), np.array(test)


def extraire(X, y, ids, images_choisies, n_classes):
    """Récupère les échantillons appartenant aux images choisies.

    Les images sont converties en float32 (0..255) et les classes en "one-hot" :
    classe 2 sur 4 -> [0, 0, 1, 0].
    """
    masque = np.isin(ids, images_choisies)
    return X[masque].astype("float32"), np.eye(n_classes, dtype="float32")[y[masque]]


# ==========================================================================
# 3. MODÈLES
# ==========================================================================
def augmentation():
    """Augmentation de données : à chaque epoch, les images sont légèrement modifiées.

    Avec peu d'images, cela "fabrique" des variantes (photo un peu penchée, plus sombre...).
    Ces couches ne sont actives que pendant l'entraînement.
    PAS de retournement horizontal : "tourner à gauche" deviendrait "tourner à droite".
    """
    return keras.Sequential([
        layers.RandomRotation(0.05),                          # rotation de +/- 5 % de tour (~18 deg)
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),                   # décalage de +/- 10 %
        layers.RandomContrast(0.25),
        layers.RandomBrightness(0.25, value_range=(0, 255)),
    ], name="augmentation")


def construire_scratch(n_classes):
    """CNN fait maison : 3 blocs [Conv-BN-ReLU x2 -> MaxPool -> Dropout], puis classification."""
    entree = keras.Input((TAILLE, TAILLE, 3))
    x = augmentation()(entree)
    x = layers.Rescaling(1 / 255.0)(x)                        # pixels 0..255 -> 0..1
    for filtres in (32, 64, 128):                             # de plus en plus de filtres
        for _ in range(2):
            x = layers.Conv2D(filtres, 3, padding="same", use_bias=False)(x)  # détecte des motifs
            x = layers.BatchNormalization()(x)                # stabilise l'apprentissage
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)                          # divise la taille de l'image par 2
        x = layers.Dropout(0.25)(x)                           # éteint 25 % des neurones (anti-surapprentissage)
    x = layers.GlobalAveragePooling2D()(x)                    # moyenne chaque carte -> un vecteur
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    sortie = layers.Dense(n_classes, activation="softmax")(x) # probabilité de chaque classe
    return keras.Model(entree, sortie, name="cnn_scratch")


def construire_transfer(n_classes, poids="imagenet"):
    """Transfer learning : MobileNetV2 pré-entraîné + une nouvelle tête de classification."""
    base = keras.applications.MobileNetV2(
        input_shape=(TAILLE, TAILLE, 3),
        include_top=False,        # on retire la dernière couche (1000 classes d'ImageNet)
        weights=poids)            # poids appris sur ImageNet
    base.trainable = False        # phase 1 : on gèle le réseau pré-entraîné

    entree = keras.Input((TAILLE, TAILLE, 3))
    x = augmentation()(entree)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)             # pixels 0..255 -> -1..1 (attendu par MobileNetV2)
    x = base(x, training=False)                               # training=False : BatchNorm reste en mode inférence
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    sortie = layers.Dense(n_classes, activation="softmax")(x) # NOTRE couche, entraînée sur nos panneaux
    return keras.Model(entree, sortie, name="mobilenetv2_transfer"), base


def compiler(modele, lr):
    """Choix de l'optimiseur (Adam), de la fonction de perte et de la métrique."""
    modele.compile(
        optimizer=keras.optimizers.Adam(lr),
        # label_smoothing : évite que le modèle soit "trop sûr de lui" (aide quand il y a peu de données)
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"])


def callbacks():
    return [
        # On arrête si la validation ne s'améliore plus pendant 8 epochs, et on revient aux meilleurs poids
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        # Si ça stagne 3 epochs, on divise le learning rate par 2
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7),
    ]


# ==========================================================================
# 4. ENTRAÎNEMENT + ÉVALUATION + EXPORT
# ==========================================================================
def entrainer(args):
    keras.utils.set_random_seed(GRAINE)
    rng = np.random.default_rng(GRAINE)
    sortie = Path(args.sortie)
    sortie.mkdir(exist_ok=True)

    # --- Données ---
    X, y, ids, noms, etiq_img = charger_ou_construire(
        args.data, sortie / "dataset_cache.npz", args.reconstruire)
    n = len(noms)
    print(f"{len(X)} panneaux, {n} classes")

    img_train, img_val, img_test = decouper_par_image(etiq_img, rng)
    X_tr, Y_tr = extraire(X, y, ids, img_train, n)
    X_va, Y_va = extraire(X, y, ids, img_val, n)
    X_te, Y_te = extraire(X, y, ids, img_test, n)
    print(f"train={len(X_tr)}  validation={len(X_va)}  test={len(X_te)}")

    # Poids de classes : une classe rare compte plus dans la perte, une classe fréquente moins
    comptes = np.bincount(np.argmax(Y_tr, axis=1), minlength=n)
    poids_classes = {i: len(Y_tr) / (n * max(c, 1)) for i, c in enumerate(comptes)}

    fit = dict(batch_size=BATCH, validation_data=(X_va, Y_va),
               class_weight=poids_classes, callbacks=callbacks())

    # --- Entraînement ---
    if args.mode == "scratch":
        modele = construire_scratch(n)
        compiler(modele, 1e-3)
        modele.fit(X_tr, Y_tr, epochs=args.epochs or 80, **fit)
    else:
        modele, base = construire_transfer(n, args.poids)
        # Phase 1 : seule la nouvelle couche apprend (learning rate "normal")
        compiler(modele, 1e-3)
        modele.fit(X_tr, Y_tr, epochs=args.epochs or 15, **fit)
        # Phase 2 (fine-tuning) : on dégèle les 30 dernières couches de MobileNetV2 et on les
        # ajuste très doucement (lr 100x plus petit) pour ne pas détruire ce qu'elles savent déjà
        base.trainable = True
        for couche in base.layers[:-30]:
            couche.trainable = False
        compiler(modele, 1e-5)                # il faut recompiler après avoir changé trainable
        fit["callbacks"] = callbacks()        # nouveaux callbacks pour la phase 2
        modele.fit(X_tr, Y_tr, epochs=args.epochs or 30, **fit)

    # --- Évaluation finale sur le jeu de TEST (jamais utilisé pour régler le modèle) ---
    if len(X_te):
        perte, acc = modele.evaluate(X_te, Y_te, verbose=0)
        print(f"\nTEST : accuracy = {acc:.3f}  (perte = {perte:.3f})")

        y_vrai = np.argmax(Y_te, axis=1)
        y_pred = np.argmax(modele.predict(X_te, verbose=0), axis=1)
        # Matrice de confusion : ligne = vraie classe, colonne = classe prédite
        cm = np.zeros((n, n), dtype=int)
        np.add.at(cm, (y_vrai, y_pred), 1)
        np.savetxt(sortie / "matrice_confusion.csv", cm, fmt="%d", delimiter=",")
        # Les erreurs les plus fréquentes = cases hors diagonale les plus grandes
        erreurs = cm.copy()
        np.fill_diagonal(erreurs, 0)
        print("Confusions les plus fréquentes :")
        for k in np.argsort(erreurs, axis=None)[::-1][:5]:
            i, j = divmod(k, n)
            if erreurs[i, j] == 0:
                break
            print(f"  {noms[i]} pris pour {noms[j]} : {erreurs[i, j]} fois")

    # --- EXPORT : le modèle entraîné + la liste des classes ---
    modele.save(sortie / "modele_panneaux.keras")
    with open(sortie / "classes.json", "w", encoding="utf-8") as f:
        json.dump({"classes": noms, "taille": TAILLE}, f, ensure_ascii=False, indent=2)
    print(f"\nModèle exporté dans {sortie}/ (modele_panneaux.keras + classes.json)")


# ==========================================================================
# 5. PRÉDICTION AVEC LE MODÈLE DÉJÀ ENTRAÎNÉ (aucun réentraînement)
# ==========================================================================
def predire(args):
    sortie = Path(args.sortie)
    # Rechargement : le fichier .keras contient l'architecture ET les poids appris
    modele = keras.saving.load_model(sortie / "modele_panneaux.keras")
    with open(sortie / "classes.json", encoding="utf-8") as f:
        noms = json.load(f)["classes"]

    chemin = Path(args.image)
    img = ouvrir_image(chemin)
    boite = (0, 0, img.width, img.height)           # par défaut : toute l'image
    chemin_json = chemin.with_suffix(".json")
    if chemin_json.is_file():                       # s'il y a un JSON, on recadre sur le panneau
        _, ann, objets = lire_annotation(chemin_json)
        if objets:
            boite = mettre_a_l_echelle(objets[0][1], img, ann)
    else:
        print("(pas de JSON : image entière utilisée ; le modèle a été entraîné sur des "
              "panneaux recadrés, la précision peut baisser)")

    x = np.asarray(recadrer(img, boite), dtype="float32")[None]   # [None] -> lot d'une image
    probas = modele.predict(x, verbose=0)[0]
    print(f"Prédictions pour {chemin.name} :")
    for i in np.argsort(probas)[::-1][:3]:          # les 3 classes les plus probables
        print(f"  {probas[i]*100:5.1f} %  {noms[i]}")


# ==========================================================================
# POINT D'ENTRÉE
# ==========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sous = ap.add_subparsers(dest="commande", required=True)

    e = sous.add_parser("entrainer", help="entraîne le modèle et l'exporte")
    e.add_argument("--data", default="data", help="dossier des images + JSON")
    e.add_argument("--mode", choices=["transfer", "scratch"], default="transfer")
    e.add_argument("--sortie", default="modele", help="dossier d'export")
    e.add_argument("--reconstruire", action="store_true", help="ignorer le cache des images")
    e.add_argument("--epochs", type=int, default=None, help="forcer le nombre d'epochs (tests)")
    e.add_argument("--poids", default="imagenet", help="'imagenet' (défaut) ou 'none'")

    p = sous.add_parser("predire", help="prédit la classe d'une image avec le modèle exporté")
    p.add_argument("--image", required=True)
    p.add_argument("--sortie", default="modele")

    args = ap.parse_args()
    if getattr(args, "poids", None) == "none":
        args.poids = None
    {"entrainer": entrainer, "predire": predire}[args.commande](args)


if __name__ == "__main__":
    main()
