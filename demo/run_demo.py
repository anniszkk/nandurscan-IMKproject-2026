"""
NandurScan - Demo dengan Gambar Statis
Untuk testing deteksi tanpa kamera fisik.
Berikan path ke gambar daun sendiri melalui argumen --image.

Cara pakai:
    python demo/run_demo.py                          # pakai gambar contoh bawaan
    python demo/run_demo.py --image ./foto_daun.jpg  # pakai foto sendiri
    python demo/run_demo.py --image ./foto_daun.jpg --model ./inference/tflite/nandurscan_fp16.tflite
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.engine import NandurScanInference


def create_sample_leaf_image(width=640, height=480) -> np.ndarray:
    """
    Membuat gambar sample daun sintetis untuk demo.
    Latar hijau dengan bercak kuning-coklat seperti daun sakit.
    """
    import cv2

    # Background hijau (tanah/latar)
    img = np.full((height, width, 3), (40, 80, 40), dtype=np.uint8)

    # Gambar daun utama (elips hijau)
    cx, cy = width // 2, height // 2
    cv2.ellipse(img, (cx, cy), (200, 140), -20, 0, 360, (45, 130, 45), -1)
    cv2.ellipse(img, (cx, cy), (200, 140), -20, 0, 360, (30, 100, 30),  2)

    # Tulang daun
    cv2.line(img, (cx - 190, cy + 80), (cx + 190, cy - 80), (25, 90, 25), 3)
    for i in range(-5, 6):
        start = (cx + i * 30, cy + int(i * (-20)))
        end   = (start[0] + 30, start[1] - 40)
        cv2.line(img, start, end, (25, 90, 25), 1)

    # Bercak penyakit (bulat kuning-coklat, simulasi early blight)
    spots = [
        (cx - 60, cy - 30, 25, (40, 130, 180)),
        (cx + 40, cy + 20, 18, (35, 110, 160)),
        (cx - 20, cy + 50, 20, (30,  90, 140)),
        (cx + 80, cy - 50, 14, (45, 120, 170)),
        (cx - 90, cy + 40, 16, (40, 100, 150)),
    ]
    for sx, sy, sr, sc in spots:
        cv2.circle(img, (sx, sy), sr,      sc, -1)
        cv2.circle(img, (sx, sy), sr - 5,  (20, 60, 100), -1)
        cv2.circle(img, (sx, sy), sr,      (20, 70, 110),  1)

    img = cv2.GaussianBlur(img, (3, 3), 0)

    noise = np.random.randint(-8, 8, img.shape, dtype=np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def run_demo_on_image(image_path: str, model_path: str, threshold: float):
    """Menjalankan deteksi pada satu gambar dan menampilkan hasilnya."""
    import cv2

    # ── Load engine ───────────────────────────────────────────────────────────
    use_mock = (model_path is None) or (not os.path.exists(model_path))
    engine = NandurScanInference(
        tflite_path    = model_path,
        conf_threshold = threshold,
        use_mock       = use_mock,
    )

    if use_mock:
        print("[NandurScan Demo] Mode DEMO: menggunakan prediksi simulasi")
    else:
        print(f"[NandurScan Demo] Model: {model_path}")

    # ──load atau buat gambar ────────────────────────────────────────────────────
    if image_path and os.path.exists(image_path):
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[ERROR] Tidak bisa membaca gambar: {image_path}")
            sys.exit(1)
        print(f"[NandurScan Demo] Gambar: {image_path} ({frame.shape[1]}x{frame.shape[0]})")
    else:
        print("[NandurScan Demo] Membuat gambar sample daun sintetis...")
        frame = create_sample_leaf_image()

    # ── Inferensi ─────────────────────────────────────────────────────────────
    print("[NandurScan Demo] Mendeteksi...")
    result = engine.predict_frame(frame)

    # ── Menampilkan hasil ───────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  HASIL DETEKSI NANDURSCAN")
    print("="*55)

    if result is None:
        print("  Tidak ada deteksi (confidence di bawah threshold)")
        print(f"  Coba kurangi --threshold (sekarang: {threshold:.0%})")
    else:
        status = "SEHAT" if result.is_healthy else "PENYAKIT TERDETEKSI"
        print(f"  Status     : {status}")
        print(f"  Kelas      : {result.class_name}")
        print(f"  Confidence : {result.confidence:.1%}")
        if result.bbox:
            bx, by, bw, bh = result.bbox
            print(f"  BBox       : x={bx}, y={by}, w={bw}, h={bh}")
        print()

        if result.top_k:
            print("  Top 3 prediksi:")
            for i, pred in enumerate(result.top_k):
                bar = "█" * int(pred["confidence"] * 20)
                print(f"  {i+1}. [{bar:<20}] {pred['confidence']:.1%}  {pred['class_name']}")

        hint = engine.get_treatment_hint(result.class_name)
        print(f"\n  Saran NandurCare: {hint}")

    print("="*55)

    # ── Visualisasi dengan OpenCV ──────────────────────────────────────────────
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from app.nandurscan import draw_overlay, draw_scanning_overlay

        display = frame.copy()
        if result:
            display = draw_overlay(display, result, show_topk=True)
        else:
            display = draw_scanning_overlay(display, 0)

        # menyimpan hasil ke file
        out_path = "demo_result.jpg"
        cv2.imwrite(out_path, display)
        print(f"\n[NandurScan Demo] Hasil tersimpan: {out_path}")

        # menampilkan (jika ada display)
        try:
            cv2.imshow("NandurScan Demo", display)
            print("[NandurScan Demo] Tekan tombol apa saja untuk menutup...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("[NandurScan Demo] Tidak ada display, lihat demo_result.jpg")

    except ImportError as e:
        print(f"[NandurScan Demo] Install opencv-python: pip install opencv-python ({e})")


def main():
    parser = argparse.ArgumentParser(description="NandurScan Demo - Gambar Statis")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path ke gambar daun (JPG/PNG). Tanpa arg = gambar sample sintetis.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./inference/tflite/nandurscan_fp16.tflite",
        help="Path ke model TFLite (opsional)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.30,
        help="Minimum confidence (default lebih rendah untuk demo)",
    )
    args = parser.parse_args()
    run_demo_on_image(args.image, args.model, args.threshold)


if __name__ == "__main__":
    main()
