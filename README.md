# Zorlu Görüntüleme Koşullarında Yüz Tespiti ve Kişi Sayma

**Klasik yöntem (Haar Cascade) ile YOLOv11n-face karşılaştırması** · Sayısal Görüntü İşleme dersi proje ödevi

Hazırlayan: Melisa Uslu (Öğrenci No: …)

Bu projede 25 özgün fotoğraftaki 48 yüz, iki dedektörle ve dört farklı görüntü sürümüyle tespit edilip sayıldı. Amaç, aydınlatma koşullarının ve görüntü iyileştirme yöntemlerinin yüz tespit başarısını nasıl etkilediğini ölçmek ve şu soruya cevap aramak:

> **Görsel olarak daha iyi görünen bir görüntü her zaman daha yüksek yüz tespit başarısı sağlar mı?**

---

## Öne çıkan sonuçlar

| Dedektör | Sürüm | TP | FP | FN | Precision | Recall | **F1** | MAE | Süre (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Haar | Ham | 29 | 26 | 19 | 0.527 | 0.604 | **0.563** | 1.08 | 221.5 |
| Haar | Parlaklık / kontrast | 31 | 17 | 17 | 0.646 | 0.646 | **0.646** | 0.80 | 214.3 |
| Haar | Histogram eşitleme | 34 | 29 | 14 | 0.540 | 0.708 | **0.613** | 1.16 | 313.7 |
| Haar | CLAHE | 33 | 44 | 15 | 0.429 | 0.688 | **0.528** | 1.56 | 269.7 |
| YOLO | Ham | 46 | 0 | 2 | 1.000 | 0.958 | **0.979** | 0.08 | 32.5 |
| YOLO | Parlaklık / kontrast | 45 | 0 | 3 | 1.000 | 0.938 | **0.968** | 0.12 | 32.4 |
| YOLO | Histogram eşitleme | 48 | 0 | 0 | 1.000 | 1.000 | **1.000** | 0.00 | 31.6 |
| YOLO | CLAHE | 48 | 0 | 0 | 1.000 | 1.000 | **1.000** | 0.00 | 27.6 |

*25 fotoğraf, 48 referans yüz, IoU ≥ 0.50. Süre: yalnızca dedektörün ortalama çıkarım süresi, CPU.*

- **YOLO** bütün deneylerde daha başarılı (F1 0.968–1.000), hiç yanlış tespit yapmadı ve yaklaşık **7–10 kat daha hızlı**.
- **Haar** özellikle küçük yüzlerde (ham F1 0.457) ve karanlıkta (Recall 0.50) zorlandı; yan dönük yüzleri büyük ölçüde kaçırdı.
- **İyileştirmenin etkisi dedektöre bağlı.** Histogram eşitleme ve CLAHE, YOLO'nun karanlıkta kaçırdığı iki yüzü buldurdu. Haar'da ise kaçırılan yüzleri azaltırken duvar dokusunu ve sensör gürültüsünü de belirginleştirdi; yanlış tespitler 26'dan 44'e çıktı.
- **Araştırma sorusunun cevabı: hayır.** En çok ayrıntıyı gösteren sürüm (CLAHE, entropi 7.20 bit) Haar'da en kötü sonucu, en az ayrıntılı sürüm (parlaklık/kontrast, 6.10 bit) en iyi sonucu verdi.

---

## Yöntem

```mermaid
flowchart LR
    A[Fotoğraflar<br/>data/raw] --> B[Hazırlama<br/>prepare_dataset.py]
    B --> C[Etiketleme<br/>label_tool.py]
    C --> D[İyileştirme<br/>ham · parlaklık/kontrast<br/>histogram eşitleme · CLAHE]
    D --> E[Tespit<br/>Haar Cascade · YOLOv11n-face]
    E --> F[Değerlendirme<br/>IoU ≥ 0.50, bire bir eşleştirme]
    F --> G[Sonuçlar<br/>results/*.csv · figures/]
```

1. **Veri kümesi:** 25 özgün fotoğraf, üç koşul. Dosya adının ön eki koşulu belirtir.

   | Ön ek | Koşul | Fotoğraf | Yüz |
   |---|---|---:|---:|
   | `normal_` | Normal ışık | 11 | 20 |
   | `dusuk_` | Düşük ışık | 7 | 14 |
   | `kucuk_` | Zorlayıcı durum: küçük yüz | 7 | 14 |

2. **Hazırlama:** EXIF yönüne göre döndürme, uzun kenarı 1280 piksele küçültme, EXIF bilgilerini (konum, cihaz) silme.
3. **Etiketleme:** Görünen her yüz, projeye özel araçla (`label_tool.py`) fareyle elle işaretlendi. Biçim: her satır bir yüz, `x1 y1 x2 y2` (piksel).
4. **İyileştirme:** Parlaklık/kontrast ve histogram eşitleme hazır fonksiyon kullanılmadan yazıldı; CLAHE için OpenCV kullanıldı.
5. **Tespit:** 2 dedektör × 4 sürüm = **8 kontrollü deney.** Fotoğraflar, etiketler ve parametreler bütün deneylerde aynı.
6. **Değerlendirme:** Tahminler referans kutularla **IoU ≥ 0.50** koşulunda bire bir (açgözlü) eşleştirildi. TP, FP, FN, Precision, Recall, F1, sayma hatası (MAE) ve süre raporlandı.

---

## Kurulum

Python 3.10 – 3.13 gerekir.

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

> OpenCV 5.x'te Haar Cascade ana paketten çıkarıldığı için `requirements.txt` OpenCV'yi 4.x sürümüne sabitler.

### Veri hakkında not

Gizlilik nedeniyle **fotoğraflar (`data/`) ve sonuç dosyaları (`results/`) bu depoda bulunmaz** (`.gitignore`). Deneyleri çalıştırmak için `data/images/` klasörüne fotoğrafları ve `data/labels/` klasörüne etiket dosyalarını koyun.

---

## Çalıştırma

Komutlar proje ana klasöründen çalıştırılır.

```bash
python src/config.py             # model dosyaları yerinde mi kontrol et
python src/run_experiments.py    # 8 deney -> results/*.csv, results/run_info.json, results/vis/
python src/make_figures.py       # grafikler -> results/figures/
python src/verify_hist_eq.py     # elle yazılan histogram eşitlemeyi cv2.equalizeHist ile karşılaştır
python src/flowchart.py          # akış şeması -> docs/akis_semasi.png
```

Veri kümesini sıfırdan oluşturmak için:

```bash
python src/prepare_dataset.py    # data/raw -> data/images
python src/label_tool.py         # yüzleri etiketle -> data/labels/
```

### Tek fotoğrafta deneme

```bash
python src/demo_detect.py data/images/dusuk_04.jpg          # iki dedektör, yüz sayısı ve süre
python src/demo_detect.py yeni_foto.jpg hepsi               # 4 sürüm × 2 dedektör
python src/demo_enhance.py data/images/dusuk_04.jpg         # 4 sürüm ve histogramları
python src/demo_metrics.py                                  # IoU ve metrik hesabı örneği
```

### Arayüz

```bash
python src/arayuz.py
```

Tkinter ile hazırlanmış masaüstü arayüzü:

- Fotoğrafları **sürükleyip bırakarak** (bir veya birden fazla fotoğraf ya da bir klasör) veya "Fotoğraf Aç" ile yükleme. JPG, PNG, JFIF, BMP ve WEBP desteklenir.
- Haar, YOLO veya ikisini yan yana çalıştırma; dört görüntü sürümü arasında geçiş.
- Haar (scaleFactor, minNeighbors, minSize), YOLO (conf, NMS IoU) ve iyileştirme (α, β, CLAHE clipLimit ve karo) parametrelerini kaydırıcılarla değiştirme. "Varsayılan ayarlar" düğmesi rapordaki değerlere döner.
- `data/images` içindeki etiketli fotoğraflarda referans kutuları çizme ve TP / FP / FN, Precision, Recall, F1 gösterme.
- `←` `→` tuşlarıyla fotoğraflar arasında geçiş; sonucu PNG olarak kaydetme.

Sürükle-bırak için `tkinterdnd2` paketi gerekir (`requirements.txt` içinde); paket yoksa arayüz "Fotoğraf Aç" düğmesiyle çalışmaya devam eder. Arayüzdeki ayarlar `config.py`'yi değiştirmez.

---

## Proje yapısı

```
├── README.md
├── requirements.txt
├── models/
│   ├── haarcascade_frontalface_default.xml   Haar Cascade modeli
│   └── yolov11n-face.pt                      YOLO yüz modeli
├── data/                       (depoda yok)
│   ├── images/                 deneylerde kullanılan fotoğraflar
│   └── labels/                 referans kutular, her fotoğraf için bir .txt
├── src/
│   ├── config.py               bütün sabit parametreler
│   ├── dataset.py              fotoğraf ve etiket okuma/yazma
│   ├── prepare_dataset.py      fotoğrafları hazırlama
│   ├── label_tool.py           etiketleme aracı
│   ├── enhance.py              görüntü iyileştirme yöntemleri
│   ├── verify_hist_eq.py       histogram eşitleme doğrulaması
│   ├── detectors.py            Haar Cascade ve YOLOv11n-face
│   ├── metrics.py              IoU, eşleştirme, Precision / Recall / F1
│   ├── run_experiments.py      bütün deneyler
│   ├── make_figures.py         grafikler
│   ├── flowchart.py            akış şeması
│   ├── demo_detect.py          tek fotoğrafta tespit
│   ├── demo_enhance.py         tek fotoğrafta iyileştirme ve histogram
│   ├── demo_metrics.py         metrik hesabı örneği
│   └── arayuz.py               masaüstü arayüzü
├── results/                    (depoda yok) deney çıktıları
└── docs/akis_semasi.png        akış şeması
```

### Çıktı dosyaları (`results/`)

| Dosya | İçerik |
|---|---|
| `summary.csv` | 8 deneyin özeti (Precision, Recall, F1, MAE, süre) |
| `summary_by_condition.csv` | aynı özet, koşul bazında |
| `per_image.csv` | her fotoğrafın her deneydeki gerçek/tahmin sayısı, TP/FP/FN, sayma hatası, süreler |
| `predictions.csv` | her tahmin kutusu (`x1 y1 x2 y2`), skoru, eşleşip eşleşmediği ve IoU değeri |
| `image_stats.csv` | her sürümün ortalama parlaklık, kontrast (gri std) ve entropi değeri |
| `run_info.json` | parametreler, model kaynakları, kütüphane sürümleri, makine bilgisi |
| `vis/<dedektör>/<sürüm>/` | kutuları çizilmiş görüntüler (yeşil: referans, mavi: doğru tespit, kırmızı: yanlış tespit, turuncu: kaçırılan yüz) |
| `figures/` | rapordaki grafikler |

---

## Kullanılan hazır modeller

| Model | Ayrıntı | Kaynak |
|---|---|---|
| Haar Cascade (Viola–Jones) | `haarcascade_frontalface_default.xml` · 24×24 pencere, 25 aşama, 2913 zayıf sınıflandırıcı | [OpenCV](https://github.com/opencv/opencv/tree/4.x/data/haarcascades) |
| YOLOv11n-face | `yolov11n-face.pt` · sürüm 1.0.0 · ≈2.6 milyon parametre · yalnızca `face` sınıfı · WIDER FACE ile eğitilmiş | [akanametov/yolo-face](https://github.com/akanametov/yolo-face) |
| Ultralytics | YOLO modellerini çalıştıran kütüphane | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) |

YOLO modeli doğrudan indirme adresi: <https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt>

## Sabit deney ayarları (`src/config.py`)

| Parametre | Değer |
|---|---|
| Görüntü boyutu | uzun kenar 1280 px (en-boy oranı korunur) |
| Parlaklık / kontrast | `g = 1.4 · f + 30`, 0–255 aralığına kırpılır (elle yazıldı) |
| Histogram eşitleme | YCrCb'nin Y kanalında, CDF tabanlı (elle yazıldı, `cv2.equalizeHist` kullanılmadı) |
| CLAHE | YCrCb'nin Y kanalında, clipLimit 2.0, karo 8×8 (`cv2.createCLAHE`) |
| Haar Cascade | scaleFactor 1.1, minNeighbors 5, minSize 24×24, gri görüntü |
| YOLOv11n-face | conf 0.25, NMS IoU 0.45, imgsz 640, CPU |
| Eşleştirme | IoU ≥ 0.50, bire bir, açgözlü (IoU'ya göre sıralı) |
| Süre ölçümü | 3 tekrar ortalaması, ısınma çağrısından sonra; `infer_ms` = yalnızca dedektör, `e2e_ms` = iyileştirme + dedektör |

Parametreler test görüntülerine göre ayarlanmadı; bütün fotoğraflarda ve bütün deneylerde aynıdır. Dedektörler deterministiktir.

## Elle yazılan algoritmalar

`src/enhance.py` içinde hazır fonksiyon kullanılmadan yazıldı:

- `equalize_hist_gray()`: histogram → kümülatif dağılım (CDF) → dönüşüm tablosu → piksel eşleme. `src/verify_hist_eq.py` ile `cv2.equalizeHist` sonucuyla piksel piksel aynı olduğu doğrulandı.
- `brightness_contrast()`: doğrusal nokta işlemi `g = α·f + β`.

---

## Yapay zekâ kullanımı

Kaynak kodun ve belgelerin hazırlanmasında Claude (Anthropic) yapay zekâ asistanından yararlanıldı. Kod okundu, çalıştırıldı ve bütün sonuçlar kendi deneylerimden elde edildi; etiketleme elle yapıldı.

## Etik ve gizlilik

Fotoğraflar yalnızca proje sahibini ve bilgilendirilmiş onay veren bir kişiyi içerir; çocuk görüntüsü yoktur. EXIF bilgileri silinmiştir ve fotoğraflar bu depoda paylaşılmamıştır. Yüz tanıma veya kimlik etiketleme yapılmamıştır; yalnızca "yüz var" kutusu çizilmiştir.
