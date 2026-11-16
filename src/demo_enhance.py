"""
Bir fotoğrafa 4 sürümü uygular ve yan yana gösterir + histogramlarını çizer.
Raporda "iyileştirme yöntemleri" şekli olarak kullanılabilir.

    python src/demo_enhance.py                 # proje kökündeki test.jpg
    python src/demo_enhance.py yol/foto.jpg
"""
import sys

import cv2
import matplotlib.pyplot as plt

from config import RESULTS_DIR, ROOT
from enhance import ENHANCERS

TITLES = {"ham": "Ham", "parlaklik_kontrast": "Parlaklık/kontrast",
          "hist_esitleme": "Histogram eşitleme", "clahe": "CLAHE"}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "test.jpg")
    img = cv2.imread(path)
    if img is None:
        print(f"Görüntü okunamadı: {path}")
        return
    scale = min(1.0, 1280 / max(img.shape[:2]))           # büyük fotoğrafı küçült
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
    out_path = RESULTS_DIR / "demo_enhance.png"
    fig.savefig(out_path, dpi=120)
    print("Kaydedildi:", out_path)
    plt.show()


if __name__ == "__main__":
    main()