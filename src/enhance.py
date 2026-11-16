"""
ADIM 3 — Görüntü iyileştirme yöntemleri.

Üç yöntem:
  1. Parlaklık/kontrast ayarı    -> KENDİ YAZDIĞIMIZ (NumPy, hazır fonksiyon yok)
  2. Histogram eşitleme          -> KENDİ YAZDIĞIMIZ (NumPy, cv2.equalizeHist KULLANILMADI)
  3. CLAHE (adaptif hist. eşit.) -> OpenCV'nin hazır cv2.createCLAHE fonksiyonu

Renkli görüntüde histogram eşitleme nasıl yapılır?
  R, G, B kanallarını ayrı ayrı eşitlemek renkleri bozar (yüz mor/yeşil olabilir).
  Bu yüzden görüntüyü YCrCb renk uzayına çeviriyoruz: Y = parlaklık, Cr/Cb = renk.
  Sadece Y kanalını eşitleyip geri çeviriyoruz; böylece renk korunur, aydınlık değişir.
  YOLO renkli görüntü kullandığı için bu önemli. Haar zaten griye çevirip çalışır.
"""
import cv2
import numpy as np

from config import BC_ALPHA, BC_BETA, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID


# ------------------------------------------------------------------ yardımcı
def _apply_on_luminance(img_bgr: np.ndarray, func) -> np.ndarray:
    """func'ı yalnızca parlaklık (Y) kanalına uygular, renkleri korur."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = func(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# ------------------------------------------------- 1) Parlaklık ve kontrast
def brightness_contrast(img: np.ndarray, alpha: float = BC_ALPHA, beta: float = BC_BETA) -> np.ndarray:
    """
    Doğrusal nokta işlemi:  g(x, y) = alpha * f(x, y) + beta
      alpha > 1  -> kontrast artar (değerler birbirinden uzaklaşır)
      beta  > 0  -> tüm piksel değerleri yukarı kayar (görüntü aydınlanır)
    Sonuç 0..255 aralığına kırpılır (taşan pikseller beyaza/siyaha "doyar").
    """
    out = alpha * img.astype(np.float32) + beta
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------- 2) Histogram eşitleme (elle yazıldı)
def equalize_hist_gray(gray: np.ndarray) -> np.ndarray:
    """
    Tek kanallı (8 bit) görüntü için histogram eşitleme, hazır fonksiyon kullanmadan.

    Adımlar:
      1. Histogram:  h[k] = değeri k olan piksel sayısı        (k = 0..255)
      2. Kümülatif dağılım (CDF):  cdf[k] = h[0] + h[1] + ... + h[k]
      3. Dönüşüm tablosu (LUT):
             T[k] = round( (cdf[k] - cdf_min) / (N - cdf_min) * 255 )
         N = toplam piksel sayısı, cdf_min = sıfır olmayan en küçük CDF değeri.
         Böylece en koyu kullanılan ton 0'a, en açık ton 255'e gider ve
         aradaki tonlar piksel sıklığına göre eşit aralıklara yayılır.
      4. Her piksel yeni değerine eşlenir:  g(x, y) = T[ f(x, y) ]
    """
    assert gray.dtype == np.uint8 and gray.ndim == 2
    hist = np.bincount(gray.ravel(), minlength=256)        # 1
    cdf = np.cumsum(hist)                                   # 2
    n = gray.size
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    if n == cdf_min:                                        # tek renkli görüntü: değişiklik yok
        return gray.copy()
    lut = np.round((cdf - cdf_min) / (n - cdf_min) * 255)   # 3
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray]                                        # 4 (NumPy indeksleme ile eşleme)


def histogram_equalization(img_bgr: np.ndarray) -> np.ndarray:
    """Renkli görüntüde, yalnızca parlaklık kanalına elle yazılmış eşitleme."""
    return _apply_on_luminance(img_bgr, equalize_hist_gray)


# ------------------------------------------------------------ 3) CLAHE
_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)


def clahe(img_bgr: np.ndarray) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization.
    Görüntü 8x8 karoya bölünür, her karoda ayrı histogram eşitleme yapılır
    (yerel kontrast artar: ters ışıkta karanlık kalan yüz kendi bölgesine göre açılır).
    clipLimit histogramdaki tepeleri kırparak gürültünün aşırı büyümesini önler.
    Karo sınırlarındaki geçişler bilineer enterpolasyonla yumuşatılır.
    """
    return _apply_on_luminance(img_bgr, _clahe.apply)


# ----------------------------------------------------------- sürüm tablosu
ENHANCERS = {
    "ham": lambda img: img,
    "parlaklik_kontrast": brightness_contrast,
    "hist_esitleme": histogram_equalization,
    "clahe": clahe,
}