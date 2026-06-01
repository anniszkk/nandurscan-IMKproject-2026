# NandurScan AI — Kode Deteksi Penyakit Tanaman

Implementasi AI untuk fitur **NandurScan** dari proposal Nandur.AI (GEMASTIK XVIII).
Deteksi penyakit tanaman real-time via kamera dengan bounding box overlay.

## Struktur Project

```
nandurscan/
├── model/
│   └── train.py              ← Training CNN (MobileNetV2 + PlantVillage)
├── inference/
│   ├── engine.py             ← Inference engine (preprocessing + TFLite)
│   ├── export_tflite.py      ← Konversi Keras → TFLite (float16 / INT8)
│   └── tflite/               ← Output .tflite (dibuat saat export)
├── app/
│   └── nandurscan.py         ← Kamera real-time + bounding box overlay
├── demo/
│   └── run_demo.py           ← Demo dengan gambar statis (tanpa kamera)
└── requirements.txt
```

## Cara Pakai

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Coba demo (tanpa training, tanpa kamera)
```bash
python demo/run_demo.py
```
Akan membuat gambar sample daun sintetis dan menjalankan deteksi simulasi.
Hasil disimpan ke `demo_result.jpg`.

```bash
# Pakai foto daun sendiri
python demo/run_demo.py --image /path/ke/foto_daun.jpg
```

### 3. Coba kamera live (mode demo/simulasi)
```bash
python app/nandurscan.py --demo
```
Membuka jendela kamera real-time dengan overlay NandurScan (prediksi simulasi).

### 4. Training model sungguhan

**Download dataset PlantVillage:**
```bash
# Dari Kaggle (butuh akun):
# https://www.kaggle.com/datasets/emmarex/plantdisease
# Atau via tensorflow_datasets:
pip install tensorflow-datasets
python -c "import tensorflow_datasets as tfds; tfds.load('plant_village')"
```

**Jalankan training:**
```bash
python model/train.py --data_dir ./data/PlantVillage --epochs 20
```
Training ~2-4 jam di GPU, ~10-20 jam di CPU.
Output: `./saved_model/nandurscan_final.keras`

**Export ke TFLite:**
```bash
python inference/export_tflite.py \
    --model_path ./saved_model/nandurscan_final.keras \
    --output_dir ./inference/tflite \
    --data_dir ./data/PlantVillage
```
Output: `nandurscan_fp16.tflite` (~8MB) dan `nandurscan_int8.tflite` (~4MB)

### 5. Jalankan dengan model sungguhan
```bash
python app/nandurscan.py --model ./inference/tflite/nandurscan_fp16.tflite
```

## Kontrol Keyboard (saat kamera berjalan)

| Tombol | Fungsi |
|--------|--------|
| Q / ESC | Keluar |
| S | Screenshot |
| C | Ganti kamera |
| + / - | Naik/turun confidence threshold |
| H | Toggle bantuan |

## Notes: Tekan tombol fn + tombol yang sesuai jika menggunakan laptop dengan fungsi tombol multimedia.

## Arsitektur AI

```
Frame kamera (BGR)
    │
    ▼ preprocessing (resize 224×224, normalize /255)
    │
    ▼ MobileNetV2 (ImageNet pretrained, fine-tuned PlantVillage)
    │
    ▼ Dense(256) → Dropout(0.4) → Softmax(38 kelas)
    │
    ▼ Classifier: nama penyakit + confidence
    │
    ▼ Bounding box: color segmentation (HSV) atau Grad-CAM
    │
    ▼ Overlay: rounded bbox + label pill + confidence bar
```

## Dataset: PlantVillage

- **20.6k files** daun tanaman
- **38 kelas**: 14 spesies tanaman × penyakit + healthy
- Tanaman: tomat, kentang, cabai, jagung, apel, anggur, dll
- Akurasi expected: >90% (top-1), >97% (top-3)

## Catatan Pengembangan

Untuk mengintegrasikan AI ke app NandurScan yang sesungguhnya:

1. **Bounding box lebih presisi**: Ganti estimasi HSV dengan model YOLO-Lite atau SSD
   yang ditraining dengan anotasi bbox. Dataset: PlantDoc (dengan bbox annotations).

2. **AR Overlay mobile**: Port ke TensorFlow Lite + Android (CameraX) atau iOS (AVFoundation).
   File `.tflite` langsung bisa dipakai di Android.

3. **On-device processing**: `nandurscan_int8.tflite` (~4MB) bisa berjalan di
   Snapdragon 600+ tanpa internet (semi-offline sesuai proposal).

4. **Integrasi NandurCare**: `engine.get_treatment_hint()` adalah placeholder.
   Di produksi, connect ke database NandurCare untuk jadwal pemulihan otomatis.
