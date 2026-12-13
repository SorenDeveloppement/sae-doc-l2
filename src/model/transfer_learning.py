import json
import numpy as np
import keras
from PIL import Image, ImageDraw

TAILLE = 96
MARGE = 0.10

def recadrer(img, boite):
    x1, y1, x2, y2 = boite
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    demi_cote = max(x2 - x1, y2 - y1) / 2 * (1 + 2 * MARGE)
    carre = (cx - demi_cote, cy - demi_cote, cx + demi_cote, cy + demi_cote)
    carre = tuple(int(round(v)) for v in carre)
    return img.crop(carre).resize((TAILLE, TAILLE), Image.LANCZOS)


class transfer_learning:
    NEEDS_BOX = True

    def __init__(self):
        self.__model = keras.saving.load_model("src\\model\\transfer_learning.keras")
        with open("src\\model\\classes.json", encoding="utf-8") as f:
            self.__classes = json.load(f)["classes"]

    def predict(self, image, box=None):
        image = image.convert("RGB")
        if box is None:
            box = (0, 0, image.width, image.height)

        x = np.asarray(recadrer(image, box), dtype="float32")[None]
        probas = self.__model.predict(x, verbose=0)[0]

        draw = ImageDraw.Draw(image)
        draw.rectangle(box, outline="red", width=12)

        return image, {self.__classes[i]: float(p) for i, p in enumerate(probas)}