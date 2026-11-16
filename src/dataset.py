"""
Veri kümesini okuma/yazma yardımcıları.

Etiket formatı (bilerek basit tutuldu):
    data/labels/<görüntü_adı>.txt
    Her satır bir yüz:  x1 y1 x2 y2    (sol-üst ve sağ-alt köşe, piksel)
    Boş dosya = görüntüde yüz yok (ama etiketlendi).
"""
from pathlib import Path

from config import CONDITIONS, IMAGES_DIR, LABELS_DIR

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def list_images(folder: Path = IMAGES_DIR) -> list[Path]:
    """Klasördeki görüntüleri ada göre sıralı döndürür."""
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def condition_of(image_path: Path) -> str:
    """'dusuk_03.jpg' -> 'dusuk'. Tanınmayan ön ek 'diger' olur."""
    prefix = image_path.stem.split("_")[0].lower()
    return prefix if prefix in CONDITIONS else "diger"


def label_path(image_path: Path) -> Path:
    return LABELS_DIR / f"{image_path.stem}.txt"


def read_labels(image_path: Path):
    """Referans kutuları okur. Etiket dosyası hiç yoksa None döner (= etiketlenmemiş)."""
    path = label_path(image_path)
    if not path.exists():
        return None
    boxes = []
    for line in path.read_text().splitlines():
        if line.strip():
            x1, y1, x2, y2 = map(int, line.split())
            boxes.append((x1, y1, x2, y2))
    return boxes


def write_labels(image_path: Path, boxes) -> None:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"{x1} {y1} {x2} {y2}" for x1, y1, x2, y2 in boxes]
    label_path(image_path).write_text("\n".join(lines) + ("\n" if lines else ""))