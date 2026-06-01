"""
NandurScan - Real-Time Camera App
Menampilkan kamera dan bounding box + label penyakit langsung di layar kamera

Cara pakai:
    # Mode demo (tanpa model sungguhan):
    python app/nandurscan.py --demo

    # Mode real (dengan model TFLite):
    python app/nandurscan.py --model ./inference/tflite/nandurscan_fp16.tflite

Kontrol keyboard saat jendela terbuka:
    Q / ESC  : Keluar
    S        : Screenshot (simpan frame saat ini)
    C        : Ganti kamera (jika ada lebih dari satu)
    +/-      : Sesuaikan confidence threshold
    H        : Toggle tampilan bantuan
Tekan tombol fn + tombol yang sesuai jika menggunakan laptop dengan fungsi tombol multimedia.
"""

import os
import sys
import time
import argparse
import datetime
import numpy as np

# Menambah parent directory ke path agar bisa import engine
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.engine import NandurScanInference, DetectionResult


# ── Warna UI (BGR) ────────────────────────────────────────────────────────────
COLOR_HEALTHY   = (76, 175, 80)    # hijau
COLOR_DISEASED  = (0, 100, 220)    # oranye NandurScan
COLOR_LOW_CONF  = (80, 80, 80)     # abu
COLOR_BG        = (30, 30, 30)
COLOR_WHITE     = (255, 255, 255)
COLOR_YELLOW    = (0, 200, 220)
FONT_SCALE_BIG  = 0.7
FONT_SCALE_SMALL= 0.52
FONT            = 0   # cv2.FONT_HERSHEY_SIMPLEX
LINE_THICK      = 2


def draw_rounded_rect(img, pt1, pt2, color, radius=12, thickness=2):
    """Menggambar kotak bounding box dengan sudut membulat (seperti UI NandurScan)."""
    import cv2
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, (x2 - x1) // 4, (y2 - y1) // 4)

    # Sisi horizontal dan vertikal
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)

    # Sudut bulat
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)


def draw_label_pill(img, text, x, y, bg_color, text_color=(255, 255, 255)):
    """Menggambar label dengan background pill (seperti chip di NandurScan)."""
    import cv2
    (tw, th), baseline = cv2.getTextSize(text, FONT, FONT_SCALE_BIG, LINE_THICK)
    pad_x, pad_y = 12, 8
    rect_x1 = x - pad_x
    rect_y1 = y - th - pad_y
    rect_x2 = x + tw + pad_x
    rect_y2 = y + baseline + pad_y // 2

    # Klem ke tepi frame
    h, w = img.shape[:2]
    rect_x1 = max(0, min(rect_x1, w - 1))
    rect_y1 = max(0, min(rect_y1, h - 1))
    rect_x2 = max(0, min(rect_x2, w - 1))
    rect_y2 = max(0, min(rect_y2, h - 1))

    overlay = img.copy()
    cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color, -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

    cv2.putText(img, text, (x, y), FONT, FONT_SCALE_BIG, text_color, LINE_THICK, cv2.LINE_AA)


def draw_confidence_bar(img, x, y, confidence, color, width=120, height=8):
    """Menggambar progress bar confidence."""
    import cv2
    cv2.rectangle(img, (x, y), (x + width, y + height), (60, 60, 60), -1)
    filled = int(width * confidence)
    cv2.rectangle(img, (x, y), (x + filled, y + height), color, -1)
    cv2.putText(
        img, f"{confidence * 100:.1f}%",
        (x + width + 8, y + height - 1),
        FONT, FONT_SCALE_SMALL, COLOR_WHITE, 1, cv2.LINE_AA,
    )


def draw_overlay(frame, result: DetectionResult, show_topk: bool = True):
    """
    Menggambar semua elemen overlay NandurScan di atas frame kamera.

    Elemen:
    - Bounding box dengan sudut bulat
    - Label penyakit + confidence pill
    - Progress bar confidence
    - Top-3 kandidat (opsional)
    - Status strip bawah
    """
    import cv2
    h, w = frame.shape[:2]
    color = COLOR_HEALTHY if result.is_healthy else COLOR_DISEASED

    # ── Bounding Box ──────────────────────────────────────────────────────────
    if result.bbox:
        bx, by, bw, bh = result.bbox
        draw_rounded_rect(
            frame,
            (bx, by),
            (bx + bw, by + bh),
            color,
            radius=14,
            thickness=2,
        )

        # Sudut aksen
        corner_len = 20
        ct = 3
        corners = [
            ((bx, by),            (bx + corner_len, by),      (bx, by + corner_len)),
            ((bx + bw, by),       (bx + bw - corner_len, by), (bx + bw, by + corner_len)),
            ((bx, by + bh),       (bx + corner_len, by + bh), (bx, by + bh - corner_len)),
            ((bx + bw, by + bh),  (bx + bw - corner_len, by + bh), (bx + bw, by + bh - corner_len)),
        ]
        for corner, h_pt, v_pt in corners:
            cv2.line(frame, corner, h_pt, color, ct)
            cv2.line(frame, corner, v_pt, color, ct)

        # ── Label utama di atas bounding box ──────────────────────────────────────────
        label_text = result.class_name
        label_y    = max(40, by - 14)
        draw_label_pill(frame, label_text, bx, label_y, color)

        # Confidence bar
        draw_confidence_bar(
            frame,
            bx, label_y + 10,
            result.confidence,
            color,
        )

    # ── Top-K panel (kanan bawah) ─────────────────────────────────────────────
    if show_topk and result.top_k and len(result.top_k) > 1:
        panel_x = w - 280
        panel_y = h - 120
        panel_h = 100

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (panel_x - 10, panel_y - 10),
            (w - 10, panel_y + panel_h),
            COLOR_BG, -1,
        )
        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

        cv2.putText(
            frame, "Top prediksi:", (panel_x, panel_y + 10),
            FONT, FONT_SCALE_SMALL, COLOR_YELLOW, 1, cv2.LINE_AA,
        )
        for i, pred in enumerate(result.top_k[:3]):
            y_pos = panel_y + 30 + i * 24
            bar_color = color if i == 0 else COLOR_LOW_CONF
            cv2.putText(
                frame,
                f"{i+1}. {pred['class_name'][:30]}",
                (panel_x, y_pos),
                FONT, FONT_SCALE_SMALL, COLOR_WHITE, 1, cv2.LINE_AA,
            )
            draw_confidence_bar(
                frame, panel_x, y_pos + 4,
                pred["confidence"], bar_color, width=80, height=5,
            )

    # ── Status strip bawah ────────────────────────────────────────────────────
    status_color = COLOR_HEALTHY if result.is_healthy else COLOR_DISEASED
    status_text  = "SEHAT" if result.is_healthy else "TERDETEKSI PENYAKIT"

    cv2.rectangle(frame, (0, h - 36), (w, h), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, h - 36), (180, h), status_color, -1)
    cv2.putText(
        frame, f" {status_text}",
        (4, h - 12), FONT, FONT_SCALE_SMALL, COLOR_WHITE, 1, cv2.LINE_AA,
    )

    return frame


def draw_scanning_overlay(frame, frame_count: int):
    """Overlay scanning saat sedang memproses (tanpa hasil)."""
    import cv2
    h, w = frame.shape[:2]

    # Grid scan animasi tipis
    alpha = 0.08 + 0.04 * abs(np.sin(frame_count * 0.1))
    overlay = frame.copy()

    step = 40
    for x in range(0, w, step):
        cv2.line(overlay, (x, 0), (x, h), (0, 200, 150), 1)
    for y in range(0, h, step):
        cv2.line(overlay, (0, y), (w, y), (0, 200, 150), 1)

    # Scanning line animasi
    scan_y = int((frame_count * 4) % h)
    cv2.line(overlay, (0, scan_y), (w, scan_y), (0, 255, 180), 2)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Label
    cv2.putText(
        frame, "NandurScan - Mendeteksi...",
        (w // 2 - 140, 30), FONT, FONT_SCALE_BIG, (0, 255, 180), LINE_THICK, cv2.LINE_AA,
    )

    cv2.rectangle(frame, (0, h - 36), (w, h), (0, 0, 0), -1)
    cv2.putText(
        frame, " Arahkan kamera ke tanaman",
        (4, h - 12), FONT, FONT_SCALE_SMALL, (180, 180, 180), 1, cv2.LINE_AA,
    )

    return frame


def draw_help_overlay(frame):
    """Menampilkan overlay bantuan kontrol keyboard."""
    import cv2
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 20), (320, 200), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    controls = [
        "Kontrol NandurScan:",
        "  Q / ESC  : Keluar",
        "  S        : Screenshot",
        "  C        : Ganti kamera",
        "  +/-      : Ubah threshold",
        "  H        : Tutup bantuan",
    ]
    for i, line in enumerate(controls):
        cv2.putText(
            frame, line, (32, 50 + i * 24),
            FONT, FONT_SCALE_SMALL, COLOR_WHITE, 1, cv2.LINE_AA,
        )
    return frame


def run_camera(args):
    """Loop utama kamera real-time."""
    import cv2

    print("[NandurScan] Memuat inference engine...")
    engine = NandurScanInference(
        tflite_path    = args.model if not args.demo else None,
        conf_threshold = args.threshold,
        use_mock       = args.demo,
    )

    if args.demo:
        print("[NandurScan] Mode DEMO aktif — prediksi menggunakan simulasi")
    else:
        print(f"[NandurScan] Model: {args.model}")

    print(f"[NandurScan] Confidence threshold: {args.threshold:.0%}")
    print("[NandurScan] Membuka kamera...")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Kamera {args.camera} tidak bisa dibuka. Coba --camera 0 atau --camera 1")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    os.makedirs("screenshots", exist_ok=True)

    frame_count       = 0
    last_result       = None
    last_predict_time = 0
    predict_interval  = 1.0 / args.fps   # detik antar prediksi
    show_help         = False
    current_threshold = args.threshold
    fps_counter       = []

    print("[NandurScan] Jendela kamera dibuka. Tekan H untuk bantuan, Q untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[NandurScan] Frame tidak terbaca, mencoba lagi...")
            time.sleep(0.1)
            continue

        frame_count += 1
        now = time.time()
        fps_counter.append(now)
        fps_counter = [t for t in fps_counter if now - t < 1.0]
        fps_actual  = len(fps_counter)

        # ── Menjalankan inferensi sesuai interval ────────────────────────────────
        if now - last_predict_time >= predict_interval:
            last_result       = engine.predict_frame(frame)
            last_predict_time = now
            if last_result:
                engine.conf_threshold = current_threshold

        # ── Menggambar overlay ────────────────────────────────────────────────────
        display = frame.copy()

        if last_result:
            display = draw_overlay(display, last_result, show_topk=args.topk)
        else:
            display = draw_scanning_overlay(display, frame_count)

        if show_help:
            display = draw_help_overlay(display)

        # FPS counter
        h, w = display.shape[:2]
        cv2.putText(
            display, f"FPS: {fps_actual}",
            (w - 80, 24), FONT, FONT_SCALE_SMALL, (150, 150, 150), 1, cv2.LINE_AA,
        )
        cv2.putText(
            display, f"Thr: {current_threshold:.0%}",
            (w - 90, 44), FONT, FONT_SCALE_SMALL, (150, 150, 150), 1, cv2.LINE_AA,
        )

        # ── Watermark ─────────────────────────────────────────────────────────
        mode_text = "[DEMO]" if args.demo else "[LIVE]"
        cv2.putText(
            display, f"NandurScan {mode_text}",
            (10, 24), FONT, FONT_SCALE_BIG, (0, 200, 150), LINE_THICK, cv2.LINE_AA,
        )

        cv2.imshow("NandurScan", display)

        # ── Keyboard handler ──────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):   # Q atau ESC
            break

        elif key == ord("s"):       # Screenshot
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"screenshots/nandurscan_{ts}.jpg"
            cv2.imwrite(path, display)
            print(f"[NandurScan] Screenshot: {path}")

        elif key == ord("c"):       # Ganti kamera
            next_cam = (args.camera + 1) % 4
            test_cap = cv2.VideoCapture(next_cam)
            if test_cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(next_cam)
                args.camera = next_cam
                test_cap.release()
                print(f"[NandurScan] Pindah ke kamera {next_cam}")
            else:
                test_cap.release()
                print(f"[NandurScan] Kamera {next_cam} tidak tersedia")

        elif key == ord("+") or key == ord("="):
            current_threshold = min(0.99, current_threshold + 0.05)
            print(f"[NandurScan] Threshold: {current_threshold:.0%}")

        elif key == ord("-"):
            current_threshold = max(0.10, current_threshold - 0.05)
            print(f"[NandurScan] Threshold: {current_threshold:.0%}")

        elif key == ord("h"):
            show_help = not show_help

    cap.release()
    cv2.destroyAllWindows()
    print("[NandurScan] Selesai.")


def main():
    parser = argparse.ArgumentParser(
        description="NandurScan - Real-time plant disease detection"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./inference/tflite/nandurscan_fp16.tflite",
        help="Path ke file TFLite model",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Mode demo tanpa model (prediksi simulasi)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Index kamera (0 = kamera default)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Resolusi lebar kamera",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Resolusi tinggi kamera",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=5,
        help="Frekuensi prediksi per detik (default 5, hemat CPU)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Minimum confidence untuk menampilkan deteksi (0.0-1.0)",
    )
    parser.add_argument(
        "--topk",
        action="store_true",
        default=True,
        help="Tampilkan panel top-3 kandidat",
    )

    args = parser.parse_args()
    run_camera(args)


if __name__ == "__main__":
    main()
