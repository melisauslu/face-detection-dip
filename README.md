# Zorlu Görüntüleme Koşullarında Yüz Tespiti ve Kişi Sayma
### Klasik Yöntem (Haar Cascade) ve YOLO Karşılaştırması

Sayısal Görüntü İşleme dersi proje ödevi.

**Grup üyeleri:**
- Öğrenci No — Ad Soyad
- Öğrenci No — Ad Soyad
- Öğrenci No — Ad Soyad

## Projenin amacı
Aynı fotoğraflar üzerinde klasik bir yüz dedektörü (Haar Cascade / Viola–Jones) ile yalnızca yüz sınıfı için eğitilmiş bir YOLO modeli (YOLOv11n-face) karşılaştırılmıştır. Her fotoğraf 4 sürümde denenmiştir: ham, parlaklık/kontrast ayarlı, histogram eşitlenmiş ve CLAHE uygulanmış. Başarı TP, FP, FN, Precision, Recall, F1, sayma hatası (MAE) ve çalışma süresi ile ölçülmüştür.

## Klasör yapısı
```
├── README.md                   bu dosya
├── requirements.txt            bağımlılık listesi
├── models/
│   ├── haarcascade_frontalface_default.xml   Haar Cascade modeli
│   └── yolov11n-face.pt                      YOLO yüz modeli
├── data/
│   ├── images/                 deneylerde kullanılan fotoğraflar (uzun kenar 1280 px, EXIF silinmiş)
│   └── labels/                 referans yüz kutuları; her fotoğraf için bir .txt (satır başına "x1 y1 x2 y2")
├── src/
│   ├── config.py               TÜM sabit parametreler
│   ├── dataset.py              görüntü / etiket okuma-yazma yardımcıları
│   ├── prepare_dataset.py      data/raw -> data/images (yön düzeltme, küçültme, EXIF silme)
│   ├── label_tool.py           etiketleme aracı (fare ile kutu çizme)
│   ├── enhance.py              parlaklık-kontrast ve histogram eşitleme (elle yazıldı), CLAHE
│   ├── verify_hist_eq.py       elle yazılan histogram eşitlemeyi cv2.equalizeHist ile karşılaştırır
│   ├── detectors.py            Haar Cascade + YOLOv11n-face
│   ├── metrics.py              IoU, bire bir eşleştirme, Precision / Recall / F1
│   ├── run_experiments.py      tüm deneyler (2 dedektör x 4 sürüm) -> results/
│   ├── make_figures.py         grafikler -> results/figures/
│   ├── flowchart.py            akış şeması -> docs/akis_semasi.png
│   ├── demo_detect.py          canlı gösterim: bir fotoğrafta iki dedektör
│   ├── demo_enhance.py         canlı gösterim: 4 iyileştirme sürümü + histogramlar
│   ├── demo_metrics.py         canlı gösterim: IoU / TP / FP / FN / F1 örneği (fotoğraf gerekmez)
│   └── arayuz.py               deneme arayüzü: fotoğraf yükle, ayarları değiştir, sonucu gör
├── results/                    deney çıktıları (CSV tablolar, şekiller, kutu çizili görüntüler)
└── docs/akis_semasi.png        akış şeması
```

**Görüntü koşulları** (dosya adının ön eki koşulu belirtir, her koşulda en az 5 fotoğraf):
| Ön ek | Koşul |
|---|---|
| `normal_XX.jpg` | Normal ışık |
| `dusuk_XX.jpg` | Düşük ışık |
| `kucuk_XX.jpg` | Zorlayıcı durum: küçük yüz |

## Kurulum
Python 3.10 – 3.13 gereklidir.
```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```
Not: OpenCV 5.x sürümünde Haar Cascade ana paketten çıkarıldığı için `requirements.txt` OpenCV'yi 4.x sürümüne sabitler.

## Tekrarlanabilir çalıştırma adımları
Komutlar proje ana klasöründen çalıştırılır.
```bash
python src/config.py             # 0) modeller yerinde mi kontrol et
python src/run_experiments.py    # 1) 2 dedektör x 4 sürüm = 8 deney -> results/*.csv, results/vis/
python src/make_figures.py       # 2) grafikler -> results/figures/
python src/verify_hist_eq.py     # 3) elle yazılan histogram eşitlemenin doğrulaması
python src/flowchart.py          # 4) akış şeması -> docs/akis_semasi.png
```
Veri kümesini sıfırdan oluşturmak için kullanılan adımlar:
```bash
python src/prepare_dataset.py    # data/raw -> data/images
python src/label_tool.py         # yüzleri etiketle -> data/labels/
```
Orijinal telefon fotoğrafları (`data/raw`) gizlilik nedeniyle (EXIF konum bilgisi) teslim edilmemiştir. Deneyler `data/images` ve `data/labels` klasörleriyle yukarıdaki 1–4. adımlardan itibaren aynen tekrarlanabilir.

### Çıktılar (`results/`)
| Dosya | İçerik |
|---|---|
| `summary.csv` | 8 deneyin özet tablosu (Precision, Recall, F1, MAE, süre) |
| `summary_by_condition.csv` | aynı tablo, koşul bazında |
| `per_image.csv` | görüntü başına gerçek/tahmin sayısı, TP/FP/FN, sayma hatası, süreler |
| `predictions.csv` | her tahmin kutusu, skoru, eşleşip eşleşmediği ve IoU değeri |
| `image_stats.csv` | her sürümün ortalama parlaklık, kontrast (std) ve entropi değeri |
| `run_info.json` | kullanılan parametreler, kütüphane sürümleri, model kaynakları, makine bilgisi |
| `vis/<dedektör>/<sürüm>/` | kutuları çizilmiş görüntüler (yeşil = referans, mavi = doğru tespit, kırmızı = yanlış tespit, turuncu = kaçırılan yüz) |
| `figures/` | rapordaki grafikler |

## Canlı gösterim
```bash
python src/demo_detect.py data/images/dusuk_04.jpg     # iki dedektör, yüz sayısı ve süre
python src/demo_enhance.py data/images/dusuk_04.jpg    # 4 iyileştirme sürümü ve histogramları
python src/demo_metrics.py                             # IoU ve metrik hesabı örneği
```
### Deneme arayüzü
```bash
python src/arayuz.py
```
Fotoğrafları pencereye sürükleyip bırakarak (bir veya birden fazla fotoğraf ya da bir klasör; `tkinterdnd2` paketi gerekir) veya "Fotoğraf Aç" ile yükleyip dedektörü (Haar / YOLO / ikisi) ve görüntü sürümünü seçerek sonucu anında görmeyi sağlar. Haar (scaleFactor, minNeighbors, minSize), YOLO (conf, NMS IoU) ve iyileştirme (α, β, CLAHE clipLimit ve karo) parametreleri kaydırıcılarla değiştirilebilir; "Varsayılan ayarlar" rapordaki değerlere döner. Fotoğraf `data/images` içindeyse referans kutular da çizilir ve TP / FP / FN, Precision, Recall, F1 gösterilir. Arayüzdeki ayarlar `config.py`'yi değiştirmez. Tkinter Python ile birlikte gelir; ek kurulum gerekmez.

Hoca bir parametreyi değiştirmek isterse yalnızca `src/config.py` düzenlenip ilgili betik yeniden çalıştırılır (ör. `HAAR_PARAMS["minNeighbors"]`, `YOLO_PARAMS["conf"]`).

## Kullanılan hazır modeller
| Model | Dosya / sürüm | Kaynak (web) |
|---|---|---|
| Haar Cascade (Viola–Jones) | `haarcascade_frontalface_default.xml` (OpenCV 4.x) | https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml |
| YOLOv11n-face (WIDER FACE ile eğitilmiş, yalnızca "face" sınıfı) | `yolov11n-face.pt`, release 1.0.0 | https://github.com/akanametov/yolo-face |
| Ultralytics (YOLO kütüphanesi) | sürüm `results/run_info.json` içinde | https://github.com/ultralytics/ultralytics |

YOLO modeli doğrudan indirme adresi:
https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt

## Sabit deney ayarları (`src/config.py`)
| Parametre | Değer |
|---|---|
| Görüntü boyutu | uzun kenar 1280 px (en-boy oranı korunur) |
| Parlaklık / kontrast | `g = 1.4 · f + 30` (0–255 aralığına kırpılır), elle yazıldı |
| Histogram eşitleme | YCrCb Y kanalında, elle yazıldı (`cv2.equalizeHist` kullanılmadı) |
| CLAHE | YCrCb Y kanalında, clipLimit 2.0, karo 8×8 (`cv2.createCLAHE`) |
| Haar Cascade | scaleFactor 1.1, minNeighbors 5, minSize 24×24 |
| YOLOv11n-face | conf 0.25, NMS IoU 0.45, imgsz 640, CPU |
| Eşleştirme | IoU ≥ 0.50, bire bir (greedy) |
| Süre ölçümü | 3 tekrar ortalaması; `infer_ms` = yalnızca dedektör, `e2e_ms` = iyileştirme + dedektör (dosya okuma ve çizim hariç), her iki dedektör CPU'da |

Eşikler test görüntülerine göre ayarlanmamıştır; tüm görüntülerde ve tüm deneylerde aynıdır. Dedektörler deterministiktir, rastgelelik yoktur.

## Kendi yazdığımız algoritmalar
`src/enhance.py` içinde hazır fonksiyon kullanılmadan yazılmıştır:
- `equalize_hist_gray()`: histogram → kümülatif dağılım (CDF) → normalizasyon → look-up table. Doğruluğu `src/verify_hist_eq.py` ile `cv2.equalizeHist` karşılaştırılarak gösterilir.
- `brightness_contrast()`: doğrusal nokta işlemi `g = α·f + β`.

## Yapay zekâ kullanımı beyanı
Kaynak kodun hazırlanmasında Claude (Anthropic) yapay zekâ asistanından yararlanılmıştır. Kod grup üyelerince incelenmiş, çalıştırılmış ve sonuçlar doğrulanmıştır.

## Etik ve gizlilik
Fotoğraflar yalnızca grup üyelerinin ve onayı alınan kişilerin yüzlerini içerir; çocuk görüntüsü yoktur. Fotoğraflardaki EXIF bilgileri (konum, cihaz) silinmiştir. Yüz tanıma veya kimlik etiketleme yapılmamıştır; yalnızca "yüz var" kutusu çizilmiştir.
