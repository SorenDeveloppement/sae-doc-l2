import os
import json
import glob
import numpy as np
import keras
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, BatchNormalization, Dropout, GlobalAveragePooling2D, Dense
from PIL import Image
from sklearn.model_selection import train_test_split

# --- 1. PARAMÈTRES ---
DATA_DIR = "photo_labels"
IMG_SIZE = 512
BATCH_SIZE = 16
EPOCHS = 40

# --- 2. CHARGEMENT DES IMAGES ET DES JSON LABELME ---
def load_labelme_dataset(folder, img_size):
    json_files = sorted(glob.glob(os.path.join(folder, "*.json")))
    
    all_labels = set()
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
            for shape in data.get("shapes", []):
                all_labels.add(shape["label"])
    
    classes = sorted(list(all_labels))
    label_to_idx = {label: i for i, label in enumerate(classes)}
    print(f"Classes détectées ({len(classes)}) : {classes}")

    X_images, Y_classes, Y_bboxes = [], [], []

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not data.get("shapes"):
            continue

        img_path = os.path.join(os.path.dirname(jf), os.path.basename(data["imagePath"]))
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
        img_array = np.array(img, dtype=np.float32) / 255.0

        w, h = data["imageWidth"], data["imageHeight"]
        shape = data["shapes"][0]
        class_idx = label_to_idx[shape["label"]]

        xs = [p[0] for p in shape["points"]]
        ys = [p[1] for p in shape["points"]]
        xmin, xmax = max(0, min(xs)), min(w, max(xs))
        ymin, ymax = max(0, min(ys)), min(h, max(ys))

        bbox = [
            ((xmin + xmax) / 2.0) / w,
            ((ymin + ymax) / 2.0) / h,
            (xmax - xmin) / w,
            (ymax - ymin) / h
        ]

        X_images.append(img_array)
        Y_classes.append(class_idx)
        Y_bboxes.append(bbox)

    X = np.array(X_images, dtype=np.float32)
    Y_cls = keras.utils.to_categorical(Y_classes, num_classes=len(classes))
    Y_box = np.array(Y_bboxes, dtype=np.float32)
    
    return X, Y_cls, Y_box, classes

# --- 3. ARCHITECTURE DU CNN ---
def build_cnn(img_size, num_classes):
    inpx = Input(shape=(img_size, img_size, 3))

    x = Conv2D(16, (3, 3), padding='same', activation='relu')(inpx)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    feat = GlobalAveragePooling2D()(x)
    feat = Dropout(0.4)(feat)

    cls_branch = Dense(128, activation='relu')(feat)
    out_class = Dense(num_classes, activation='softmax', name='class_output')(cls_branch)

    box_branch = Dense(128, activation='relu')(feat)
    out_bbox = Dense(4, activation='sigmoid', name='bbox_output')(box_branch)

    return Model(inputs=[inpx], outputs=[out_class, out_bbox])

# --- 4. COMPILATION ET ENTRAÎNEMENT ---
if __name__ == "__main__":
    X, Y_cls, Y_box, classes = load_labelme_dataset(DATA_DIR, IMG_SIZE)

    with open("classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f)

    X_train, X_test, y_cls_train, y_cls_test, y_box_train, y_box_test = train_test_split(
        X, Y_cls, Y_box, test_size=0.2, random_state=42
    )

    model = build_cnn(IMG_SIZE, len(classes))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            'class_output': 'categorical_crossentropy',
            'bbox_output': 'mse'
        },
        loss_weights={
            'class_output': 1.0,
            'bbox_output': 5.0
        },
        metrics={
            'class_output': 'accuracy'
        }
    )

    checkpoint = keras.callbacks.ModelCheckpoint(
        'model_panneaux_512.keras',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )

    model.fit(
        X_train,
        {'class_output': y_cls_train, 'bbox_output': y_box_train},
        validation_data=(X_test, {'class_output': y_cls_test, 'bbox_output': y_box_test}),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint]
    )