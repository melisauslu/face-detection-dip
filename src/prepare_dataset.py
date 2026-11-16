"""
Telefondan gelen fotoğrafları deneye hazırlar.

    python src/prepare_dataset.py

data/raw/ içindeki her fotoğraf için:
  1. Telefonun "döndürme" bilgisine (EXIF) göre doğru yöne çevrilir
     (cv2.imread bunu otomatik yapar).
  2. Uzun kenarı MAX_SIDE pikseli geçiyorsa küçültülür (en-boy oranı korunur).
  3. data/images/ altına yeniden JPG olarak kaydedilir. Yeniden kaydetme EXIF
     bilgisini (GPS konumu, telefon modeli vb.) siler, bu da gizlilik için iyidir.

Ham görüntüler değiştirilmez. Etiketleme ve tüm deneyler data/images/ içindeki
AYNI görüntüler üzerinde yürütülür.
"""
import cv2

from config import IMAGES_DIR, MAX_SIDE, RAW_DIR
from dataset import condition_of, list_images


def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    raws = list_images(RAW_DIR)
    if not raws:
        print(f"{RAW_DIR} boş. Fotoğrafları normal_01.jpg, dusuk_01.jpg, kucuk_01.jpg ... adlarıyla buraya koyun.")
        return

    counts = {}
    for path in raws:
        img = cv2.imread(str(path))           # EXIF yönünü uygular
        if img is None:
            print(f"  ! okunamadı (HEIC olabilir, JPG'ye çevirin): {path.name}")
            continue
        h, w = img.shape[:2]
        scale = min(1.0, MAX_SIDE / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        out = IMAGES_DIR / f"{path.stem}.jpg"
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cond = condition_of(path)
        counts[cond] = counts.get(cond, 0) + 1
        print(f"  {path.name:25s} {w}x{h} -> {img.shape[1]}x{img.shape[0]}")

    print("\nKoşul başına görüntü sayısı:", counts)
    for cond, n in counts.items():
        if n < 5:
            print(f"  ! UYARI: '{cond}' koşulunda {n} görüntü var, en az 5 gerekli.")


if __name__ == "__main__":
    main()