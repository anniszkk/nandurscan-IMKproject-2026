"""
NandurScan - Export ke TFLite
Konversi model Keras → TFLite (INT8 quantized) untuk deployment mobile/semi-offline

Cara pakai:
    python inference/export_tflite.py \
        --model_path ./saved_model/nandurscan_final.keras \
        --output_dir ./inference/tflite \
        --data_dir ./data/PlantVillage    (opsional, untuk representative dataset)
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path


IMG_SIZE = 224


def load_representative_dataset(data_dir: str, num_samples: int = 200):
    """
    Bagian untuk calibration data (INT8 quantization).
    Ambil sampel acak dari dataset untuk menentukan range nilai.
    """
    import glob, random
    from PIL import Image

    image_paths = glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)
    image_paths += glob.glob(os.path.join(data_dir, "**", "*.JPG"), recursive=True)
    image_paths += glob.glob(os.path.join(data_dir, "**", "*.png"), recursive=True)

    if len(image_paths) == 0:
        print("[NandurScan] WARNING: Tidak ada gambar ditemukan, pakai float16 saja.")
        return None

    random.shuffle(image_paths)
    sample_paths = image_paths[:num_samples]

    def representative_dataset_gen():
        for path in sample_paths:
            try:
                img = Image.open(path).convert("RGB")
                img = img.resize((IMG_SIZE, IMG_SIZE))
                arr = np.array(img, dtype=np.float32) / 255.0
                arr = np.expand_dims(arr, axis=0)
                yield [arr]
            except Exception:
                continue

    return representative_dataset_gen


def export_float16(model: tf.keras.Model, output_path: str):
    """Mengonversi ke TFLite dengan float16 quantization (ukuran ~2x lebih kecil, akurasi hampir sama)."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[NandurScan] Float16 TFLite → {output_path} ({size_mb:.2f} MB)")
    return output_path


def export_int8(model: tf.keras.Model, output_path: str, data_dir: str = None):
    """
    Mengonversi ke INT8 quantized TFLite.
    Paling kecil ukurannya (~4x lebih kecil dari float32), optimal untuk mobile.
    Memerlukan representative dataset untuk kalibrasi.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if data_dir:
        rep_dataset = load_representative_dataset(data_dir)
        if rep_dataset:
            converter.representative_dataset = rep_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type  = tf.float32  
            converter.inference_output_type = tf.float32
            print("[NandurScan] Menggunakan representative dataset untuk INT8 kalibrasi...")

    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[NandurScan] INT8 TFLite → {output_path} ({size_mb:.2f} MB)")
    return output_path


def validate_tflite(tflite_path: str, num_test: int = 10):
    """Mengecek apakah model TFLite bisa dijalankan."""
    print(f"\n[NandurScan] Validasi TFLite: {tflite_path}")

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"  Input shape : {input_details[0]['shape']}")
    print(f"  Input dtype : {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}")

    # Test dengan dummy input
    for i in range(num_test):
        dummy = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])
        pred_class = np.argmax(output[0])
        confidence = float(np.max(output[0]))

    print(f"  Contoh output kelas terakhir: {pred_class} (conf: {confidence:.3f})")
    print("  [OK] TFLite model berfungsi normal")
    return True


def save_metadata(output_dir: str, class_mapping_path: str = None):
    """menyimpan metadata model (class names, versi, dll) dalam format JSON."""
    import json
    from datetime import datetime

    metadata = {
        "model_name": "NandurScan",
        "version": "1.0.0",
        "input_size": IMG_SIZE,
        "export_date": datetime.now().isoformat(),
        "framework": "TensorFlow Lite",
        "base_model": "MobileNetV2",
        "description": "Klasifikasi penyakit tanaman untuk NandurScan feature",
    }

    if class_mapping_path and os.path.exists(class_mapping_path):
        classes = {}
        with open(class_mapping_path) as f:
            for line in f:
                if ": " in line:
                    idx, name = line.strip().split(": ", 1)
                    classes[int(idx)] = name
        metadata["classes"] = classes
        metadata["num_classes"] = len(classes)

    meta_path = os.path.join(output_dir, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[NandurScan] Metadata disimpan ke {meta_path}")


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[NandurScan] Memuat model dari: {args.model_path}")
    model = tf.keras.models.load_model(args.model_path)
    model.summary()

    # Export float16 (recommended untuk kebanyakan device)
    fp16_path = str(output_dir / "nandurscan_fp16.tflite")
    export_float16(model, fp16_path)
    validate_tflite(fp16_path)

    # Export INT8 jika ada data direktori
    if args.data_dir:
        int8_path = str(output_dir / "nandurscan_int8.tflite")
        export_int8(model, int8_path, args.data_dir)
        validate_tflite(int8_path)

    # menyimpan metadata
    class_map_path = os.path.join(
        os.path.dirname(args.model_path), "class_mapping.txt"
    )
    save_metadata(str(output_dir), class_map_path if os.path.exists(class_map_path) else None)

    print(f"\n[NandurScan] Export selesai! File ada di: {output_dir}")
    print("  Selanjutnya jalankan: python app/nandurscan.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NandurScan TFLite Export")
    parser.add_argument("--model_path", type=str,
                        default="./saved_model/nandurscan_final.keras",
                        help="Path ke model Keras (.keras)")
    parser.add_argument("--output_dir", type=str,
                        default="./inference/tflite",
                        help="Direktori output TFLite")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="(Opsional) Path dataset untuk INT8 calibration")
    args = parser.parse_args()
    main(args)
