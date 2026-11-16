"""
Bir fotoğrafa 4 sürümü (ham, parlaklık/kontrast, histogram eşitleme, CLAHE)
uygular, yan yana gösterir ve histogramlarını çizer.
Raporda "iyileştirme yöntemleri" şekli olarak kullanılır.

Fotoğraf şu sırayla aranır:
    1. Komut satırında verilen dosya:   python src/demo_enhance.py data/images/dusuk_01.jpg
    2. Proje kökündeki test.jpg / test.jpeg / test.png
    3. data/images/ içindeki ilk "dusuk_" fotoğrafı, yoksa ilk fotoğraf
    4. Hiçbiri yoksa ultralytics ile gelen örnek fotoğraf (bus.jpg)
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from config import IMAGES_DIR, MAX_SIDE, RESULTS_DIR, ROOT
from enhance import ENHANCERS

TITLES = {"ham": "Ham", "parlaklik_kontrast": "Parlaklık/kontrast",
          "hist_esitleme": "Histogram eşitleme", "clahe": "CLAHE"}
EXTS = (".jpg", ".jpeg", ".png")


def find_image() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for ext in EXTS:
        if (ROOT / f"test{ext}").exists():
            return ROOT / f"test{ext}"
    if IMAGES_DIR.exists():
        images = sorted(p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in EXTS)
        dark = [p for p in images if p.name.startswith("dusuk_")]
        if dark or images:
            return (dark or images)[0]
    from ultralytics.utils import ASSETS
    print("Proje fotoğrafı bulunamadı, örnek fotoğraf kullanılıyor.")
    return ASSETS / "bus.jpg"


def main():
    path = find_image()
    img = cv2.imread(str(path))
    if img is None:
        print(f"Görüntü okunamadı: {path}")
        return
    print("Kullanılan fotoğraf:", path)
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))          # büyük fotoğrafı küçült
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for col, (name, func) in enumerate(ENHANCERS.items()):
        out = func(img)
        axes[0, col].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))   # matplotlib RGB bekler
        axes[0, col].set_title(TITLES[name])
        axes[0, col].axis("off")
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        axes[1, col].hist(gray.ravel(), bins=256, range=(0, 256), color="gray")
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_yticks([])
    axes[1, 0].set_ylabel("piksel sayısı")
    fig.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"demo_enhance_{path.stem}.png"
    fig.savefig(out_path, dpi=120)
    print("Kaydedildi:", out_path)
    plt.show()


if __name__ == "__main__":
    main()