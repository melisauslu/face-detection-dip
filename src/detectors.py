"""
İki yüz dedektörü. Her ikisi de aynı arayüze sahip:

    boxes, scores = detector.detect(img_bgr)
    boxes  : [(x1, y1, x2, y2), ...]   piksel, sol-üst ve sağ-alt köşe
    scores : her kutunun güven skoru (Haar'da skor yoktur, 1.0 yazılır)

Parametreler config.py'den gelir ve deney boyunca değişmez.
"""
import cv2
import numpy as np

from config import HAAR_FILE, HAAR_PARAMS, YOLO_DEVICE, YOLO_FILE, YOLO_PARAMS


class HaarDetector:
    """
    Klasik yöntem: Viola–Jones (2001) / Haar Cascade.
      - Haar özellikleri: siyah-beyaz dikdörtgen desenler (göz bölgesi yanaktan koyudur vb.)
      - İntegral görüntü: bu özellikleri çok hızlı hesaplamayı sağlar
      - AdaBoost: binlerce özellikten en ayırt edicileri seçer
      - Kaskad: kolay "yüz değil" bölgeleri ilk aşamalarda hızla eler
    Pencere görüntü üzerinde kaydırılır ve her ölçekte (scaleFactor) tekrarlanır.
    Yalnızca GRİ görüntüde ve büyük ölçüde ÖNDEN (frontal) yüzlerde çalışır.
    """
    name = "Haar"

    def __init__(self, params: dict = HAAR_PARAMS):
        self.params = params
        self.cascade = cv2.CascadeClassifier(str(HAAR_FILE))
        if self.cascade.empty():
            raise RuntimeError(f"Haar modeli yüklenemedi: {HAAR_FILE}")
        # Isınma: ilk çağrıdaki yükleme süresi ölçümü bozmasın (YOLO'daki gibi)
        self.detect(np.zeros((480, 640, 3), np.uint8))

    def detect(self, img_bgr: np.ndarray):
        # Not: Burada bilerek cv2.equalizeHist uygulamıyoruz. Aksi halde "ham"
        # görüntü zaten eşitlenmiş olurdu ve iyileştirme karşılaştırması bozulurdu.
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        rects = self.cascade.detectMultiScale(gray, **self.params)
        # OpenCV (x, y, genişlik, yükseklik) verir -> (x1, y1, x2, y2)'ye çeviriyoruz
        boxes = [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in rects]
        return boxes, [1.0] * len(boxes)


class YoloFaceDetector:
    """
    Derin öğrenme yöntemi: YOLO ("You Only Look Once").
      - Görüntü tek seferde bir evrişimli sinir ağından (CNN) geçer.
      - Ağ, görüntünün her bölgesi için kutu koordinatları + "yüz" güven skoru üretir.
      - conf eşiğinin altındakiler atılır, NMS ile çakışan kutular tekilleştirilir.
    Kullanılan model genel "person" değil, YALNIZCA yüz sınıfı ile WIDER FACE veri
    kümesinde eğitilmiş yolov11n-face'tir (n = nano, en küçük/hızlı sürüm).
    """
    name = "YOLO"

    def __init__(self, params: dict = YOLO_PARAMS, device: str = YOLO_DEVICE):
        from ultralytics import YOLO   # yalnızca gerektiğinde içe aktar (yavaş yüklenir)

        if not YOLO_FILE.exists():
            raise FileNotFoundError(f"{YOLO_FILE} bulunamadı.")
        self.model = YOLO(str(YOLO_FILE))
        # Güvenlik kontrolü: proje "person" modelini yasaklıyor, sınıf "face" olmalı
        if list(self.model.names.values()) != ["face"]:
            raise ValueError(f"Bu bir yüz modeli değil, sınıflar: {self.model.names}")
        self.params, self.device = params, device
        # Isınma: ilk çağrı modeli belleğe yüklediği için yavaştır; süre ölçümünü bozmasın.
        self.detect(np.zeros((640, 640, 3), np.uint8))

    def detect(self, img_bgr: np.ndarray):
        res = self.model.predict(img_bgr, device=self.device, verbose=False, **self.params)[0]
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        boxes = [tuple(int(round(v)) for v in b) for b in xyxy]
        return boxes, [float(c) for c in conf]


def build_detectors():
    """Deneyde kullanılan iki dedektörü oluşturur: [Haar, YOLO]."""
    return [HaarDetector(), YoloFaceDetector()]