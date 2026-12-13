import json
import numpy as np
import keras
from PIL import Image, ImageDraw

IMG_SIZE = 512

class cnn:

    def __init__(self):
        self.__model = keras.models.load_model('src\\model\\cnn.keras')
        with open('src\\model\\classes.json', "r", encoding="utf-8") as f:
            self.__classes = json.load(f)["classes"]

    def predict(self, image):
        image = image.convert("RGB")
        orig_w, orig_h = image.size

        img_input = np.array(image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        img_input = np.expand_dims(img_input, axis=0)

        pred_cls, pred_bbox = self.__model.predict(img_input)

        class_id = int(np.argmax(pred_cls[0]))
        xc, yc, w, h = pred_bbox[0]

        xmin = (xc - w / 2) * orig_w
        ymin = (yc - h / 2) * orig_h
        xmax = (xc + w / 2) * orig_w
        ymax = (yc + h / 2) * orig_h

        draw = ImageDraw.Draw(image)
        draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=12)

        probas = {self.__classes[i]: float(p) for i, p in enumerate(pred_cls[0])}
        return image, probas
