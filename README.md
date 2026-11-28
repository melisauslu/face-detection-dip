# Zorlu Görüntüleme Koşullarında Yüz Tespiti ve Kişi Sayma

# Klasik Yöntem (Haar Cascade) ve YOLO Karşılaştırması

# 

# 

# 

# Projenin amacı

# Aynı fotoğraflar üzerinde klasik bir yüz dedektörü (Haar Cascade / Viola–Jones) ile yalnızca yüz sınıfı için eğitilmiş bir YOLO modeli (YOLOv11n-face) karşılaştırılmıştır. Her fotoğraf 4 sürümde denenmiştir: ham, parlaklık/kontrast ayarlı, histogram eşitlenmiş ve CLAHE uygulanmış. Başarı TP, FP, FN, Precision, Recall, F1, sayma hatası (MAE) ve çalışma süresi ile ölçülmüştür.

# 

# Klasör yapısı

# ├── README.md                   bu dosya

# ├── requirements.txt            bağımlılık listesi

# ├── models/

# │   ├── haarcascade\_frontalface\_default.xml   Haar Cascade modeli

# │   └── yolov11n-face.pt                      YOLO yüz modeli

# ├── data/

# │   ├── images/                 deneylerde kullanılan fotoğraflar (uzun kenar 1280 px, EXIF silinmiş)

# │   └── labels/                 referans yüz kutuları; her fotoğraf için bir .txt (satır başına "x1 y1 x2 y2")

# ├── src/

# │   ├── config.py               TÜM sabit parametreler

# │   ├── dataset.py              görüntü / etiket okuma-yazma yardımcıları

# │   ├── prepare\_dataset.py      data/raw -> data/images (yön düzeltme, küçültme, EXIF silme)

# │   ├── label\_tool.py           etiketleme aracı (fare ile kutu çizme)

# │   ├── enhance.py              parlaklık-kontrast ve histogram eşitleme (elle yazıldı), CLAHE

# │   ├── verify\_hist\_eq.py       elle yazılan histogram eşitlemeyi cv2.equalizeHist ile karşılaştırır

# │   ├── detectors.py            Haar Cascade + YOLOv11n-face

# │   ├── metrics.py              IoU, bire bir eşleştirme, Precision / Recall / F1

# │   ├── run\_experiments.py      tüm deneyler (2 dedektör x 4 sürüm) -> results/

# │   ├── make\_figures.py         grafikler -> results/figures/

# │   ├── flowchart.py            akış şeması -> docs/akis\_semasi.png

# │   ├── demo\_detect.py          canlı gösterim: bir fotoğrafta iki dedektör

# │   ├── demo\_enhance.py         canlı gösterim: 4 iyileştirme sürümü + histogramlar

# │   └── demo\_metrics.py         canlı gösterim: IoU / TP / FP / FN / F1 örneği (fotoğraf gerekmez)

# ├── results/                    deney çıktıları (CSV tablolar, şekiller, kutu çizili görüntüler)

# └── docs/akis\_semasi.png        akış şeması

# Görüntü koşulları (dosya adının ön eki koşulu belirtir, her koşulda en az 5 fotoğraf):

# 

# Ön ek	Koşul

# normal\_XX.jpg	Normal ışık

# dusuk\_XX.jpg	Düşük ışık

# kucuk\_XX.jpg	Zorlayıcı durum: küçük yüz

# Kurulum

# Python 3.10 – 3.13 gereklidir.

# 

# python -m venv venv

# venv\\Scripts\\activate            # Windows

# \# source venv/bin/activate      # macOS / Linux

# pip install -r requirements.txt

# Not: OpenCV 5.x sürümünde Haar Cascade ana paketten çıkarıldığı için requirements.txt OpenCV'yi 4.x sürümüne sabitler.

# 

# Tekrarlanabilir çalıştırma adımları

# Komutlar proje ana klasöründen çalıştırılır.

# 

# python src/config.py             

# python src/run\_experiments.py    # 1) 2 dedektör x 4 sürüm = 8 deney -> results/\*.csv, results/vis/

# python src/make\_figures.py       # 2) grafikler -> results/figures/

# python src/verify\_hist\_eq.py     # 3) elle yazılan histogram eşitlemenin doğrulaması

# python src/flowchart.py          # 4) akış şeması -> docs/akis\_semasi.png

# Veri kümesini sıfırdan oluşturmak için kullanılan adımlar:

# 

# python src/prepare\_dataset.py    # data/raw -> data/images

# python src/label\_tool.py         # yüzleri etiketle -> data/labels/

# Orijinal telefon fotoğrafları (data/raw) gizlilik nedeniyle (EXIF konum bilgisi) teslim edilmemiştir. Deneyler data/images ve data/labels klasörleriyle yukarıdaki 1–4. adımlardan itibaren aynen tekrarlanabilir.

# 

# Çıktılar (results/)

# Dosya	İçerik

# summary.csv	8 deneyin özet tablosu (Precision, Recall, F1, MAE, süre)

# summary\_by\_condition.csv	aynı tablo, koşul bazında

# per\_image.csv	görüntü başına gerçek/tahmin sayısı, TP/FP/FN, sayma hatası, süreler

# predictions.csv	her tahmin kutusu, skoru, eşleşip eşleşmediği ve IoU değeri

# image\_stats.csv	her sürümün ortalama parlaklık, kontrast (std) ve entropi değeri

# run\_info.json	kullanılan parametreler, kütüphane sürümleri, model kaynakları, makine bilgisi

# vis/<dedektör>/<sürüm>/	kutuları çizilmiş görüntüler (yeşil = referans, mavi = doğru tespit, kırmızı = yanlış tespit, turuncu = kaçırılan yüz)

# figures/	rapordaki grafikler

# Canlı gösterim

# python src/demo\_detect.py data/images/dusuk\_04.jpg     # iki dedektör, yüz sayısı ve süre

# python src/demo\_enhance.py data/images/dusuk\_04.jpg    # 4 iyileştirme sürümü ve histogramları

# python src/demo\_metrics.py                             # IoU ve metrik hesabı örneği

# Hoca bir parametreyi değiştirmek isterse yalnızca src/config.py düzenlenip ilgili betik yeniden çalıştırılır (ör. HAAR\_PARAMS\["minNeighbors"], YOLO\_PARAMS\["conf"]).

# 

# Kullanılan hazır modeller

# Model	Dosya / sürüm	Kaynak (web)

# Haar Cascade (Viola–Jones)	haarcascade\_frontalface\_default.xml (OpenCV 4.x)	https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade\_frontalface\_default.xml

# YOLOv11n-face (WIDER FACE ile eğitilmiş, yalnızca "face" sınıfı)	yolov11n-face.pt, release 1.0.0	https://github.com/akanametov/yolo-face

# Ultralytics (YOLO kütüphanesi)	sürüm results/run\_info.json içinde	https://github.com/ultralytics/ultralytics

# YOLO modeli doğrudan indirme adresi: https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt

# 

# Sabit deney ayarları (src/config.py)

# Parametre	Değer

# Görüntü boyutu	uzun kenar 1280 px (en-boy oranı korunur)

# Parlaklık / kontrast	g = 1.4 · f + 30 (0–255 aralığına kırpılır), elle yazıldı

# Histogram eşitleme	YCrCb Y kanalında, elle yazıldı (cv2.equalizeHist kullanılmadı)

# CLAHE	YCrCb Y kanalında, clipLimit 2.0, karo 8×8 (cv2.createCLAHE)

# Haar Cascade	scaleFactor 1.1, minNeighbors 5, minSize 24×24

# YOLOv11n-face	conf 0.25, NMS IoU 0.45, imgsz 640, CPU

# Eşleştirme	IoU ≥ 0.50, bire bir (greedy)

# Süre ölçümü	3 tekrar ortalaması; infer\_ms = yalnızca dedektör, e2e\_ms = iyileştirme + dedektör (dosya okuma ve çizim hariç), her iki dedektör CPU'da

# Eşikler test görüntülerine göre ayarlanmamıştır; tüm görüntülerde ve tüm deneylerde aynıdır. Dedektörler deterministiktir, rastgelelik yoktur.

# 

# Kendi yazdığımız algoritmalar

# src/enhance.py içinde hazır fonksiyon kullanılmadan yazılmıştır:

# 

# equalize\_hist\_gray(): histogram → kümülatif dağılım (CDF) → normalizasyon → look-up table. Doğruluğu src/verify\_hist\_eq.py ile cv2.equalizeHist karşılaştırılarak gösterilir.

# brightness\_contrast(): doğrusal nokta işlemi g = α·f + β.

# Yapay zekâ kullanımı beyanı

# Kaynak kodun hazırlanmasında Claude yapay zekâ asistanından yararlanılmıştır. Kod incelenmiş, çalıştırılmış ve sonuçlar doğrulanmıştır.

# 

# Etik ve gizlilik

# Fotoğraflar yalnızca grup üyelerinin ve onayı alınan kişilerin yüzlerini içerir; çocuk görüntüsü yoktur. Fotoğraflardaki EXIF bilgileri (konum, cihaz) silinmiştir. Yüz tanıma veya kimlik etiketleme yapılmamıştır; yalnızca "yüz var" kutusu çizilmiştir.

