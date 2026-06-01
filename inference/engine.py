"""
NandurScan - Inference Engine
Preprocessing frame kamera → prediksi penyakit → bounding box koordinat

Modul ini dipakai oleh app/nandurscan.py sebagai engine AI-nya.
Bisa juga diimport langsung untuk integrasi ke aplikasi lain.
"""

import os
import json
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


IMG_SIZE    = 224
CONF_THRESH = 0.50   # minimum confidence untuk ditampilkan
TOP_K       = 3      # tampilkan top-3 prediksi


@dataclass
class DetectionResult:
    """Hasil deteksi satu frame."""
    class_id:    int
    class_name:  str
    confidence:  float
    bbox:        Optional[Tuple[int, int, int, int]] = None   # (x, y, w, h) piksel
    top_k:       Optional[List[Dict]] = None                  # semua top-k kandidat
    is_healthy:  bool = False


# ── Label default (PlantVillage 38 kelas) ────────────────────────────────────
DEFAULT_LABELS = [
    "Apple - Apple scab",       "Apple - Black rot",
    "Apple - Cedar apple rust", "Apple - Healthy",
    "Blueberry - Healthy",      "Cherry - Powdery mildew",
    "Cherry - Healthy",         "Corn - Cercospora leaf spot",
    "Corn - Common rust",       "Corn - Northern leaf blight",
    "Corn - Healthy",           "Grape - Black rot",
    "Grape - Esca",             "Grape - Leaf blight",
    "Grape - Healthy",          "Orange - Haunglongbing",
    "Peach - Bacterial spot",   "Peach - Healthy",
    "Pepper - Bacterial spot",  "Pepper - Healthy",
    "Potato - Early blight",    "Potato - Late blight",
    "Potato - Healthy",         "Raspberry - Healthy",
    "Soybean - Healthy",        "Squash - Powdery mildew",
    "Strawberry - Leaf scorch", "Strawberry - Healthy",
    "Tomato - Bacterial spot",  "Tomato - Early blight",
    "Tomato - Late blight",     "Tomato - Leaf mold",
    "Tomato - Septoria leaf spot", "Tomato - Spider mites",
    "Tomato - Target spot",     "Tomato - Yellow leaf curl virus",
    "Tomato - Mosaic virus",    "Tomato - Healthy",
]


class NandurScanInference:
    """
    Engine inferensi NandurScan.
    Wraps TFLite interpreter dengan preprocessing dan postprocessing.

    Args:
        tflite_path: Path ke file .tflite
        labels_path: (Opsional) Path ke JSON/TXT berisi nama kelas
        conf_threshold: Minimum confidence untuk deteksi valid
        use_mock: Jika True, gunakan prediksi simulasi (untuk demo tanpa model)
    """

    def __init__(
        self,
        tflite_path:    str  = None,
        labels_path:    str  = None,
        conf_threshold: float = CONF_THRESH,
        use_mock:       bool  = False,
    ):
        self.conf_threshold = conf_threshold
        self.use_mock       = use_mock
        self.labels         = self._load_labels(labels_path)
        self.interpreter    = None

        if not use_mock:
            self._load_model(tflite_path)

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_labels(self, path: Optional[str]) -> List[str]:
        if path is None:
            return DEFAULT_LABELS

        if path.endswith(".json"):
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                return [data[str(i)] for i in range(len(data))]
            return data

        if path.endswith(".txt"):
            with open(path) as f:
                labels = []
                for line in f:
                    line = line.strip()
                    if ": " in line:
                        labels.append(line.split(": ", 1)[1])
                    elif line:
                        labels.append(line)
            return labels

        return DEFAULT_LABELS

    def _load_model(self, tflite_path: Optional[str]):
        if tflite_path is None or not os.path.exists(tflite_path):
            raise FileNotFoundError(
                f"[NandurScan] Model TFLite tidak ditemukan: {tflite_path}\n"
                "Jalankan dulu: python model/train.py && python inference/export_tflite.py\n"
                "Atau set use_mock=True untuk mode demo."
            )

        try:
            import tensorflow as tf
            self.interpreter = tf.lite.Interpreter(model_path=tflite_path)
            self.interpreter.allocate_tensors()
            self.input_details  = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            print(f"[NandurScan] Model dimuat: {tflite_path}")
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite
                self.interpreter = tflite.Interpreter(model_path=tflite_path)
                self.interpreter.allocate_tensors()
                self.input_details  = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"[NandurScan] Model dimuat (tflite_runtime): {tflite_path}")
            except ImportError:
                raise ImportError(
                    "Install tensorflow atau tflite_runtime:\n"
                    "  pip install tensorflow\n"
                    "atau\n"
                    "  pip install tflite-runtime"
                )

    # ── Preprocessing ─────────────────────────────────────────────────────────

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Konversi frame BGR/RGB (dari OpenCV/PIL) ke tensor model.

        Args:
            frame: numpy array shape (H, W, 3), nilai 0-255

        Returns:
            tensor shape (1, 224, 224, 3), nilai 0.0-1.0
        """
        import cv2

        # Resize ke input model
        resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

        # Normalisasi ke [0, 1]
        normalized = resized.astype(np.float32) / 255.0

        # menambah batch dimension
        return np.expand_dims(normalized, axis=0)

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_raw(self, tensor: np.ndarray) -> np.ndarray:
        """
        Jalankan inferensi, return raw probabilities.

        Returns:
            array shape (num_classes,) dengan nilai 0.0-1.0
        """
        if self.use_mock:
            return self._mock_predict()

        self.interpreter.set_tensor(self.input_details[0]["index"], tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])
        return output[0]

    def _mock_predict(self) -> np.ndarray:
        """
        Prediksi simulasi untuk demo/testing tanpa model sungguhan.
        Secara acak pilih dari beberapa penyakit umum dengan confidence realistis.
        """
        import random
        num_classes = len(self.labels)
        probs = np.random.dirichlet(np.ones(num_classes) * 0.1)

        # berikan beberapa kelas umum supaya lebih realistis
        common_diseased = [
            i for i, l in enumerate(self.labels)
            if "healthy" not in l.lower() and "Healthy" not in l
        ]
        if common_diseased:
            chosen = random.choice(common_diseased)
            probs[chosen] = random.uniform(0.55, 0.92)
            probs = probs / probs.sum()

        return probs.astype(np.float32)

    def predict_frame(self, frame: np.ndarray) -> Optional[DetectionResult]:
        """
        Jalankan deteksi pada satu frame kamera.

        Args:
            frame: numpy array BGR dari cv2.VideoCapture

        Returns:
            DetectionResult jika confidence >= threshold, None jika tidak
        """
        tensor = self.preprocess(frame)
        probs  = self.predict_raw(tensor)

        top_k_indices = np.argsort(probs)[-TOP_K:][::-1]
        top_k_results = [
            {
                "class_id":   int(idx),
                "class_name": self.labels[idx] if idx < len(self.labels) else f"Class_{idx}",
                "confidence": float(probs[idx]),
            }
            for idx in top_k_indices
        ]

        best = top_k_results[0]
        if best["confidence"] < self.conf_threshold:
            return None

        # Estimasi bounding box dari ROI tengah frame
        bbox = self._estimate_bbox(frame, probs)

        is_healthy = "healthy" in best["class_name"].lower() or \
                     "Healthy" in best["class_name"]

        return DetectionResult(
            class_id   = best["class_id"],
            class_name = best["class_name"],
            confidence = best["confidence"],
            bbox       = bbox,
            top_k      = top_k_results,
            is_healthy = is_healthy,
        )

    # ── Bounding Box ──────────────────────────────────────────────────────────

    def _estimate_bbox(
        self,
        frame: np.ndarray,
        probs: np.ndarray,
    ) -> Tuple[int, int, int, int]:
        """
        Estimasi bounding box menggunakan Grad-CAM sederhana atau
        color segmentation sebagai fallback.

        Untuk model YOLO/SSD yang sesungguhnya, ini diganti dengan
        output bbox langsung dari model.

        Returns:
            (x, y, width, height) dalam piksel
        """
        h, w = frame.shape[:2]

        # mencoba deteksi area daun dengan color segmentation (HSV green range)
        try:
            import cv2
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # Range warna daun (hijau normal dan sakit)
            lower_green = np.array([25, 40, 40])
            upper_green = np.array([90, 255, 255])
            lower_yellow = np.array([20, 80, 80])
            upper_yellow = np.array([35, 255, 255])
            lower_brown = np.array([5, 50, 30])
            upper_brown = np.array([25, 200, 150])

            mask_g = cv2.inRange(hsv, lower_green,  upper_green)
            mask_y = cv2.inRange(hsv, lower_yellow, upper_yellow)
            mask_b = cv2.inRange(hsv, lower_brown,  upper_brown)
            mask   = cv2.bitwise_or(mask_g, cv2.bitwise_or(mask_y, mask_b))

            # Morphological cleanup
            kernel = np.ones((15, 15), np.uint8)
            mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                # mengambil contour terbesar
                largest = max(contours, key=cv2.contourArea)
                area    = cv2.contourArea(largest)

                if area > (h * w * 0.02):   # minimal 2% dari frame
                    bx, by, bw, bh = cv2.boundingRect(largest)
                    padding = 15
                    bx = max(0, bx - padding)
                    by = max(0, by - padding)
                    bw = min(w - bx, bw + 2 * padding)
                    bh = min(h - by, bh + 2 * padding)
                    return (bx, by, bw, bh)

        except Exception:
            pass

        # Fallback: kotak di tengah (60% dari frame)
        pad_x = int(w * 0.20)
        pad_y = int(h * 0.20)
        return (pad_x, pad_y, w - 2 * pad_x, h - 2 * pad_y)

    # ── Utility ───────────────────────────────────────────────────────────────

    def get_treatment_hint(self, class_name: str) -> str:
        """
        Teks saran penanganan singkat berdasarkan nama penyakit.
        Di produksi, ini diambil dari database NandurCare.
        """
        hints = {
            "scab":          "Semprot fungisida. Pangkas daun terinfeksi.",
            "black rot":     "Fungisida tembaga. Buang bagian busuk.",
            "rust":          "Fungisida sulfur. Jaga sirkulasi udara.",
            "blight":        "Fungisida sistemik. Hindari penyiraman daun.",
            "leaf mold":     "Kurangi kelembapan. Semprotkan fungisida.",
            "spot":          "Fungisida tembaga. Pangkas daun bergejala.",
            "mildew":        "Semprotkan baking soda + air. Jaga kering.",
            "rot":           "Perbaiki drainase. Buang bagian terinfeksi.",
            "mosaic virus":  "Tidak ada obat. Cabut tanaman terinfeksi.",
            "curl virus":    "Kendalikan kutu putih sebagai vektor.",
            "spider mites":  "Semprot akarisida. Tingkatkan kelembapan.",
            "healthy":       "Tanaman sehat! Lanjutkan perawatan rutin.",
        }
        lower = class_name.lower()
        for keyword, hint in hints.items():
            if keyword in lower:
                return hint
        return "Konsultasikan dengan NandurCare untuk penanganan lebih lanjut."
