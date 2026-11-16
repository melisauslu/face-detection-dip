"""
Bir fotoğrafta iki dedektörü (Haar ve YOLO) çalıştırır, kutuları çizer,
yüz sayısını ve süreyi yazar.

Fotoğraf şu sırayla aranır:
    1. Komut satırında verilen dosya:   python src/demo_detect.py data/images/normal_08.jpg
    2. Proje kökündeki selfie.jpg / selfie.jpeg / selfie.png
    3. data/images/ içindeki ilk fotoğraf
    4. Hiçbiri yoksa ultralytics ile gelen örnek fotoğraf (zidane.jpg, 2 yüz)
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from config import IMAGES_DIR, MAX_SIDE, RESULTS_DIR, ROOT
from detectors import build_detectors

EXTS = (".jpg", ".jpeg", ".png")


def find_image() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for ext in EXTS:
        if (ROOT / f"selfie{ext}").exists():
            return ROOT / f"selfie{ext}"
    if IMAGES_DIR.exists():
        images = sorted(p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in EXTS)
        if images:
            return images[0]
    from ultralytics.utils import ASSETS
    print("Proje fotoğrafı bulunamadı, örnek fotoğraf kullanılıyor.")
    return ASSETS / "zidane.jpg"


def main():
    path = find_image()
    img = cv2.imread(str(path))
    if img is None:
        print(f"Görüntü okunamadı: {path}")
        return
    print("Kullanılan fotoğraf:", path)
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    detectors = build_detectors()
    fig, axes = plt.subplots(1, len(detectors), figsize=(7 * len(detectors), 6))
    for ax, det in zip(axes, detectors):
        t0 = time.perf_counter()
        boxes, scores = det.detect(img)
        ms = (time.perf_counter() - t0) * 1000

        vis = img.copy()
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
            if det.name == "YOLO":
                cv2.putText(vis, f"{s:.2f}", (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        print(f"{det.name:5s}: {len(boxes)} yüz, {ms:.0f} ms, kutular: {boxes}")
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{det.name}: {len(boxes)} yüz, {ms:.0f} ms")
        ax.axis("off")
    fig.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"demo_detect_{path.stem}.png"
    fig.savefig(out_path, dpi=110)
    print("Kaydedildi:", out_path)
    plt.show()


if __name__ == "__main__":
    main()