"""
Kendi yazdığımız histogram eşitlemenin doğruluğunu OpenCV'nin hazır fonksiyonu
(cv2.equalizeHist) ile karşılaştırır. Savunmada kanıt olarak gösterilebilir.

    python src/verify_hist_eq.py
"""
import cv2
import numpy as np

from config import IMAGES_DIR
from enhance import equalize_hist_gray


def compare(gray, label):
    ours = equalize_hist_gray(gray).astype(int)
    ref = cv2.equalizeHist(gray).astype(int)
    diff = np.abs(ours - ref)
    print(f"{label:28s} aynı piksel: %{100 * (diff == 0).mean():6.2f}   en büyük fark: {diff.max()} gri seviye")


def main():
    images = sorted(IMAGES_DIR.glob("*.jpg")) if IMAGES_DIR.exists() else []
    if images:
        for p in images:
            compare(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY), p.name)
    else:
        print("data/images boş; rastgele karanlık test görüntüleriyle deneniyor.\n")
        rng = np.random.default_rng(0)
        for i in range(5):
            compare(rng.integers(20, 120, (480, 640)).astype(np.uint8), f"rastgele_karanlik_{i}")
    print("\nFark en fazla 1 ise yalnızca ondalık yuvarlama farkıdır; algoritma aynıdır.")


if __name__ == "__main__":
    main()