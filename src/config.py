"""
Projenin TÜM sabit ayarları bu dosyada.

Proje kuralı: "Test görüntülerine göre tespit eşiklerini tek tek değiştirmeyiniz."
Bu yüzden her parametre burada BİR KEZ tanımlanır ve tüm görüntülerde, tüm
deneylerde aynen kullanılır. Savunmada hoca bir parametreyi değiştirmenizi
isterse yalnızca bu dosyayı düzenleyip deneyi yeniden çalıştırmanız yeterli.
"""
from pathlib import Path

# ---------------------------------------------------------------- Klasörler
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # telefondan gelen orijinal fotoğraflar
IMAGES_DIR = ROOT / "data" / "images"    # yeniden boyutlandırılmış, deneyde kullanılan
LABELS_DIR = ROOT / "data" / "labels"    # referans kutular (ground truth)
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# ------------------------------------------------------- Veri hazırlama
# Telefon fotoğrafları ~4000x3000 piksel olur; bu hem Haar'ı çok yavaşlatır hem de
# etiketlemeyi zorlaştırır. Uzun kenarı 1280 piksele indiriyoruz (en-boy oranı korunur).
MAX_SIDE = 1280

# Dosya adının başındaki ön ek -> koşul adı (raporda koşul bazlı tablolar için)
CONDITIONS = {
    "normal": "Normal ışık",
    "dusuk": "Düşük ışık",
    "ters": "Ters ışık",
    "kucuk": "Küçük yüz",
    "ortulu": "Kısmi örtülme",
}

# ------------------------------------------------- Haar Cascade (klasik)
# Kaynak: https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml
HAAR_FILE = MODELS_DIR / "haarcascade_frontalface_default.xml"
HAAR_PARAMS = {
    "scaleFactor": 1.1,   # her adımda pencere %10 büyütülür (küçük = daha hassas, daha yavaş)
    "minNeighbors": 5,    # bir bölgenin yüz sayılması için gereken komşu tespit sayısı (büyük = daha az FP)
    "minSize": (24, 24),  # bundan küçük yüzler aranmaz (piksel)
}

# ------------------------------------------------------ YOLO (yüz modeli)
# Kaynak: https://github.com/akanametov/yolo-face  (sürüm 1.0.0, WIDER FACE üzerinde eğitilmiş)
# İndirme: https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt
YOLO_FILE = MODELS_DIR / "yolov11n-face.pt"
YOLO_PARAMS = {
    "conf": 0.25,   # güven eşiği: bunun altındaki tahminler atılır
    "iou": 0.45,    # NMS eşiği: üst üste binen kutulardan fazlasını siler
    "imgsz": 640,   # model girdisi boyutu
}
YOLO_DEVICE = "cpu"  # adil süre karşılaştırması için ikisi de CPU'da çalışır

# --------------------------------------------- Görüntü iyileştirme
# 1) Parlaklık / kontrast:  yeni = ALPHA * eski + BETA   (0..255'e kırpılır)
BC_ALPHA = 1.4    # kontrast çarpanı (>1 kontrastı artırır)
BC_BETA = 30      # parlaklık eklentisi (>0 aydınlatır)

# 3) CLAHE (adaptif histogram eşitleme)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# Deneyde karşılaştırılan görüntü sürümleri (sıra tablolarda da bu şekilde görünür)
VERSIONS = ["ham", "parlaklik_kontrast", "hist_esitleme", "clahe"]

# --------------------------------------------------- Değerlendirme
IOU_THRESHOLD = 0.50   # proje belgesi: IoU >= 0,50 ise eşleşme sayılır
TIMING_REPEATS = 3     # süre her görüntüde 3 kez ölçülür, ortalaması alınır


if __name__ == "__main__":
    # Kontrol: bu dosyayı doğrudan çalıştırınca klasörleri ve modelleri doğrular
    print("Proje kökü:", ROOT)
    print("Haar modeli var mı:", HAAR_FILE.exists())
    print("YOLO modeli var mı:", YOLO_FILE.exists())