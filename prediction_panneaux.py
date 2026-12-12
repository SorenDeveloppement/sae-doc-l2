import json
import numpy as np
import keras
from PIL import Image, ImageDraw

IMG_SIZE = 512
model = keras.models.load_model('model_panneaux.keras')

with open("classes.json", "r", encoding="utf-8") as f:
    classes = json.load(f)

img_orig = Image.open("test_image.jpg").convert("RGB")
orig_w, orig_h = img_orig.size

img_input = np.array(img_orig.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
img_input = np.expand_dims(img_input, axis=0)

pred_cls, pred_bbox = model.predict(img_input)

class_id = np.argmax(pred_cls[0])
confidence = pred_cls[0][class_id]
xc, yc, w, h = pred_bbox[0]

print(f"Panneau détecté : {classes[class_id]} (confiance : {confidence:.2%})")

xmin = (xc - w / 2) * orig_w
ymin = (yc - h / 2) * orig_h
xmax = (xc + w / 2) * orig_w
ymax = (yc + h / 2) * orig_h

draw = ImageDraw.Draw(img_orig)
draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=4)
img_orig.save("resultat_detection.png")