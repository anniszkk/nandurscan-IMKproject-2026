"""
NandurScan - Model Training
CNN berbasis MobileNetV2 untuk klasifikasi penyakit tanaman
Dataset: PlantVillage (https://www.kaggle.com/datasets/emmarex/plantdisease)

Cara pakai:
    pip install tensorflow tensorflow-datasets matplotlib
    python model/train.py --data_dir ./data/PlantVillage --epochs 20
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE    = 224
BATCH_SIZE  = 32
NUM_CLASSES = 38   # jumlah kelas di PlantVillage


# ── Label penyakit (sesuai urutan folder PlantVillage) ────────────────────────
DISEASE_LABELS = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
    "Apple___healthy", "Blueberry___healthy", "Cherry___Powdery_mildew",
    "Cherry___healthy", "Corn___Cercospora_leaf_spot",
    "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_Black_Measles",
    "Grape___Leaf_blight", "Grape___healthy",
    "Orange___Haunglongbing", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper___Bacterial_spot", "Pepper___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch",
    "Strawberry___healthy", "Tomato___Bacterial_spot",
    "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites", "Tomato___Target_Spot",
    "Tomato___Yellow_Leaf_Curl_Virus", "Tomato___Mosaic_virus",
    "Tomato___healthy",
]


def build_data_generators(data_dir: str):
    """Membuat train/val ImageDataGenerator dengan augmentasi."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    val_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    return train_gen, val_gen


def build_model(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """
    Transfer learning: MobileNetV2 (ImageNet) → custom head.
    Phase 1: hanya train head (base frozen).
    Phase 2: fine-tune 30 layer terakhir.
    """
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False   # freeze base model untuk phase 1

    inputs  = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x       = base_model(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.BatchNormalization()(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="NandurScan_MobileNetV2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    return model, base_model


def unfreeze_for_fine_tuning(model: tf.keras.Model, base_model: tf.keras.Model):
    """unfreeze 30 layer terakhir base model untuk fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),   # learning rate lebih kecil untuk fine-tuning
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    return model


def get_callbacks(save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    return [
        callbacks.ModelCheckpoint(
            os.path.join(save_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.TensorBoard(
            log_dir=os.path.join(save_dir, "logs"),
            histogram_freq=1,
        ),
    ]


def plot_history(history, save_path: str = "training_history.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["accuracy"],     label="Train accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val accuracy")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"],     label="Train loss")
    axes[1].plot(history.history["val_loss"], label="Val loss")
    axes[1].set_title("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[NandurScan] History disimpan ke {save_path}")


def save_class_mapping(generator, save_dir: str):
    """Menyimpan mapping indeks → nama kelas ke file teks."""
    mapping = {v: k for k, v in generator.class_indices.items()}
    path = os.path.join(save_dir, "class_mapping.txt")
    with open(path, "w") as f:
        for idx in sorted(mapping):
            f.write(f"{idx}: {mapping[idx]}\n")
    print(f"[NandurScan] Class mapping disimpan ke {path}")
    return mapping


def train(args):
    print("[NandurScan] Membangun data generators...")
    train_gen, val_gen = build_data_generators(args.data_dir)

    print(f"[NandurScan] Jumlah kelas terdeteksi: {train_gen.num_classes}")
    num_classes = train_gen.num_classes

    print("[NandurScan] Membangun model MobileNetV2...")
    model, base_model = build_model(num_classes)
    model.summary()

    save_dir = args.save_dir
    cb = get_callbacks(save_dir)

    # ── Phase 1: train head saja ──────────────────────────────────────────────
    print("\n[NandurScan] Phase 1: Training classifier head (base frozen)...")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs // 2,
        callbacks=cb,
    )

    # ── Phase 2: fine-tuning ──────────────────────────────────────────────────
    print("\n[NandurScan] Phase 2: Fine-tuning 30 layer terakhir...")
    model = unfreeze_for_fine_tuning(model, base_model)
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        initial_epoch=history1.epoch[-1] + 1,
        callbacks=cb,
    )

    class CombinedHistory:
        def __init__(self, h1, h2):
            self.history = {}
            for k in h1.history:
                self.history[k] = h1.history[k] + h2.history.get(k, [])

    combined = CombinedHistory(history1, history2)
    plot_history(combined, os.path.join(save_dir, "training_history.png"))
    save_class_mapping(train_gen, save_dir)

    # menyimpan model final
    final_path = os.path.join(save_dir, "nandurscan_final.keras")
    model.save(final_path)
    print(f"\n[NandurScan] Model tersimpan di: {final_path}")
    print("[NandurScan] Jalankan inference/export_tflite.py untuk konversi ke TFLite")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NandurScan Model Training")
    parser.add_argument("--data_dir",  type=str, default="./data/PlantVillage",
                        help="Path ke folder dataset PlantVillage")
    parser.add_argument("--save_dir",  type=str, default="./saved_model",
                        help="Direktori penyimpanan model dan log")
    parser.add_argument("--epochs",    type=int, default=20,
                        help="Total epoch training")
    args = parser.parse_args()
    train(args)
