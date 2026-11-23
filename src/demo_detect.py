"""
Bir fotoğrafta iki dedektörü (Haar ve YOLO) çalıştırır, kutuları çizer,
yüz sayısını ve süreyi yazar. İsteğe bağlı olarak önce bir iyileştirme uygular.

Kullanım:
    python src/demo_detect.py <fotoğraf>                      # ham görüntü
    python src/demo_detect.py <fotoğraf> clahe                # önce CLAHE, sonra tespit
    python src/demo_detect.py <fotoğraf> hepsi                # 4 sürüm x 2 dedektör (8 panel)

Sürüm adları: ham, parlaklik_kontrast, hist_esitleme, clahe, hepsi

Fotoğraf verilmezse şu sırayla aranır:
    1. Proje kökündeki selfie.jpg / selfie.jpeg / selfie.png
    2. data/images/ içindeki ilk fotoğraf
    3. Hiçbiri yoksa ultralytics ile gelen örnek fotoğraf (zidane.jpg, 2 yüz)
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from config import IMAGES_DIR, MAX_SIDE, RESULTS_DIR, ROOT, VERSIONS
from detectors import build_detectors
from enhance import ENHANCERS

EXTS = (".jpg", ".jpeg", ".png")
TITLES = {"ham": "Ham", "parlaklik_kontrast": "Parlaklık/kontrast",
          "hist_esitleme": "Histogram eşitleme", "clahe": "CLAHE"}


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


def choose_versions() -> list[str]:
    """2. argüman: sürüm adı veya 'hepsi'. Verilmezse yalnızca ham görüntü."""
    if len(sys.argv) < 3:
        return ["ham"]
    choice = sys.argv[2].lower()
    if choice == "hepsi":
        return list(VERSIONS)
    if choice not in ENHANCERS:
        raise SystemExit(f"Bilinmeyen sürüm: {choice}. Seçenekler: {', '.join(VERSIONS)}, hepsi")
    return [choice]


def main():
    path = find_image()
    versions = choose_versions()
    img = cv2.imread(str(path))
    if img is None:
        print(f"Görüntü okunamadı: {path}")
        return
    print("Kullanılan fotoğraf:", path)
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    detectors = build_detectors()
    # satır = dedektör, sütun = sürüm
    fig, axes = plt.subplots(len(detectors), len(versions), squeeze=False,
                             figsize=(5 * len(versions) if len(versions) > 1 else 7,
                                      4.2 * len(detectors) if len(versions) > 1 else 6))
    for col, version in enumerate(versions):
        enhanced = ENHANCERS[version](img)          # iyileştirme (ham ise aynı görüntü)
        for row, det in enumerate(detectors):
            t0 = time.perf_counter()
            boxes, scores = det.detect(enhanced)
            ms = (time.perf_counter() - t0) * 1000

            vis = enhanced.copy()
            for (x1, y1, x2, y2), s in zip(boxes, scores):
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
                if det.name == "YOLO":
                    cv2.putText(vis, f"{s:.2f}", (x1, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            print(f"{TITLES[version]:20s} {det.name:5s}: {len(boxes)} yüz, {ms:.0f} ms, kutular: {boxes}")
            ax = axes[row, col]
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{det.name} | {TITLES[version]}: {len(boxes)} yüz, {ms:.0f} ms")
            ax.axis("off")
    fig.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "" if versions == ["ham"] else "_" + (sys.argv[2].lower())
    out_path = RESULTS_DIR / f"demo_detect_{path.stem}{suffix}.png"
    fig.savefig(out_path, dpi=110)
    print("Kaydedildi:", out_path)
    plt.show()


if __name__ == "__main__":
    main()
