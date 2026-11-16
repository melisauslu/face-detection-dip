"""
ADIM 2 + 4 + 5 — Tüm deneyi tek komutla çalıştırır.

    python src/run_experiments.py

Kontrollü deney düzeni:
    2 dedektör (Haar, YOLO)  x  4 görüntü sürümü (ham, parlaklık/kontrast,
    histogram eşitleme, CLAHE)  =  8 deney.
    Her deneyde AYNI görüntüler, AYNI referans etiketler, AYNI dedektör
    parametreleri kullanılır; değişen TEK şey görüntü sürümüdür.

Süre ölçümü (iki ayrı süre kaydedilir; raporda hangisinin ne olduğunu yazın):
    infer_ms : yalnızca dedektör çağrısı (griye çevirme + detectMultiScale /
               YOLO ön işleme + ağ + NMS). TIMING_REPEATS tekrarın ortalaması.
    e2e_ms   : uçtan uca = iyileştirme süresi + infer_ms
               (diskten okuma ve çizim dahil değildir).

Çıktılar (results/):
    predictions.csv          her tahmin kutusu, skoru, eşleşip eşleşmediği, IoU'su
    per_image.csv            görüntü başına sayılar, TP/FP/FN, sayma hatası, süreler
    summary.csv              8 deneyin özet tablosu (P, R, F1, MAE, süre)
    summary_by_condition.csv aynı tablo, koşul bazında (normal / düşük / küçük)
    image_stats.csv          her sürümün ortalama parlaklık, kontrast, entropi değeri
    run_info.json            parametreler, kütüphane sürümleri, model kaynağı, makine
    vis/                     kutuların çizildiği görüntüler
"""
import json
import platform
import time

import cv2
import numpy as np
import pandas as pd

import config as C
from dataset import condition_of, list_images, read_labels
from detectors import build_detectors
from enhance import ENHANCERS
from metrics import match, prf

# Çizim renkleri (BGR)
GREEN, BLUE, RED, ORANGE = (0, 200, 0), (255, 120, 0), (0, 0, 255), (0, 165, 255)


def image_stats(img_bgr):
    """'Görsel kalite' göstergeleri: ortalama parlaklık, kontrast (std), entropi."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p = np.bincount(gray.ravel(), minlength=256) / gray.size
    p = p[p > 0]
    return float(gray.mean()), float(gray.std()), float(-(p * np.log2(p)).sum())


def draw(img, gts, preds, matches, unmatched_p, unmatched_g, title):
    """Yeşil = referans, mavi = doğru tahmin (TP), kırmızı = yanlış (FP), turuncu = kaçırılan (FN)."""
    out = img.copy()
    thick = max(2, round(max(img.shape[:2]) / 500))
    for g in gts:
        cv2.rectangle(out, g[:2], g[2:], GREEN, thick)
    for j in unmatched_g:
        cv2.rectangle(out, gts[j][:2], gts[j][2:], ORANGE, thick * 2)
    for i, _, _ in matches:
        cv2.rectangle(out, preds[i][:2], preds[i][2:], BLUE, thick)
    for i in unmatched_p:
        cv2.rectangle(out, preds[i][:2], preds[i][2:], RED, thick)
    cv2.putText(out, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(out, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def timed(func, *args, repeats=1):
    """func'ı repeats kez çalıştırır; (son sonuç, ortalama ms) döndürür."""
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = func(*args)
        times.append((time.perf_counter() - t0) * 1000)
    return result, float(np.mean(times))


def summarize(df, keys):
    """Görüntü bazlı sonuçları toplar: TP/FP/FN toplamından P, R, F1; sayma hatasından MAE."""
    order = {v: i for i, v in enumerate(C.VERSIONS)}
    rows = []
    for k, g in df.groupby(keys, sort=False):
        tp, fp, fn = int(g.TP.sum()), int(g.FP.sum()), int(g.FN.sum())
        p, r, f1 = prf(tp, fp, fn)
        rows.append(dict(zip(keys, k), images=len(g), gt_faces=int(g.gt_count.sum()),
                         pred_faces=int(g.pred_count.sum()), TP=tp, FP=fp, FN=fn,
                         precision=round(p, 3), recall=round(r, 3), F1=round(f1, 3),
                         MAE=round(g.abs_count_error.mean(), 3),
                         mean_infer_ms=round(g.infer_ms.mean(), 1), mean_e2e_ms=round(g.e2e_ms.mean(), 1)))
    out = pd.DataFrame(rows)
    out["_o"] = out.version.map(order)
    return out.sort_values(["detector", "_o"] + keys[2:]).drop(columns="_o")


def write_run_info(n_images):
    import torch
    import ultralytics

    info = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "n_images": n_images,
        "versions": C.VERSIONS,
        "iou_threshold": C.IOU_THRESHOLD,
        "timing_repeats": C.TIMING_REPEATS,
        "max_side": C.MAX_SIDE,
        "haar": {"model": C.HAAR_FILE.name,
                 "source": "https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml",
                 "params": {k: list(v) if isinstance(v, tuple) else v for k, v in C.HAAR_PARAMS.items()}},
        "yolo": {"model": C.YOLO_FILE.name, "params": C.YOLO_PARAMS, "device": C.YOLO_DEVICE,
                 "source": "https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt",
                 "train_data": "WIDER FACE"},
        "enhancement": {"brightness_contrast": {"alpha": C.BC_ALPHA, "beta": C.BC_BETA},
                        "hist_equalization": "elle yazıldı (src/enhance.py), Y kanalında",
                        "clahe": {"clipLimit": C.CLAHE_CLIP_LIMIT, "tileGridSize": list(C.CLAHE_TILE_GRID)}},
        "libraries": {"python": platform.python_version(), "opencv": cv2.__version__,
                      "numpy": np.__version__, "pandas": pd.__version__,
                      "ultralytics": ultralytics.__version__, "torch": torch.__version__},
        "machine": {"os": platform.platform(), "cpu": platform.processor() or platform.machine()},
    }
    (C.RESULTS_DIR / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    all_images = list_images()
    images = [p for p in all_images if read_labels(p) is not None]
    if not images:
        print("Etiketli görüntü yok. Önce prepare_dataset.py ve label_tool.py çalıştırın.")
        return
    if len(images) < len(all_images):
        print(f"! {len(all_images) - len(images)} görüntü etiketlenmemiş, deneye ALINMADI.")
    print(f"{len(images)} görüntü, {sum(len(read_labels(p)) for p in images)} referans yüz.\n")

    detectors = build_detectors()
    pred_rows, img_rows, stat_rows = [], [], []

    for version in C.VERSIONS:
        enhance = ENHANCERS[version]
        for path in images:
            img = cv2.imread(str(path))
            gts = read_labels(path)
            enhanced, enh_ms = timed(enhance, img, repeats=C.TIMING_REPEATS)
            mean, std, ent = image_stats(enhanced)
            stat_rows.append(dict(version=version, image=path.name, condition=condition_of(path),
                                  mean_intensity=mean, contrast_std=std, entropy=ent))

            for det in detectors:
                (preds, scores), infer_ms = timed(det.detect, enhanced, repeats=C.TIMING_REPEATS)
                matches, un_p, un_g = match(preds, gts, C.IOU_THRESHOLD)
                tp, fp, fn = len(matches), len(un_p), len(un_g)

                iou_of = {i: v for i, _, v in matches}
                for i, (b, s) in enumerate(zip(preds, scores)):
                    pred_rows.append(dict(detector=det.name, version=version, image=path.name,
                                          x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=round(s, 4),
                                          matched=i in iou_of, iou=round(iou_of.get(i, 0.0), 4)))
                img_rows.append(dict(
                    detector=det.name, version=version, image=path.name, condition=condition_of(path),
                    gt_count=len(gts), pred_count=len(preds), abs_count_error=abs(len(preds) - len(gts)),
                    TP=tp, FP=fp, FN=fn,
                    infer_ms=round(infer_ms, 2), enh_ms=round(enh_ms, 2), e2e_ms=round(enh_ms + infer_ms, 2),
                ))

                vis_dir = C.RESULTS_DIR / "vis" / det.name / version
                vis_dir.mkdir(parents=True, exist_ok=True)
                title = f"{det.name} | {version} | gercek {len(gts)} / tahmin {len(preds)} | TP{tp} FP{fp} FN{fn}"
                cv2.imwrite(str(vis_dir / path.name), draw(enhanced, gts, preds, matches, un_p, un_g, title))
        print(f"  tamamlandı: {version}")

    C.RESULTS_DIR.mkdir(exist_ok=True)
    per_image = pd.DataFrame(img_rows)
    per_image.to_csv(C.RESULTS_DIR / "per_image.csv", index=False)
    pd.DataFrame(pred_rows, columns=["detector", "version", "image", "x1", "y1", "x2", "y2", "score",
                                     "matched", "iou"]).to_csv(C.RESULTS_DIR / "predictions.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(C.RESULTS_DIR / "image_stats.csv", index=False)

    summary = summarize(per_image, ["detector", "version"])
    summary.to_csv(C.RESULTS_DIR / "summary.csv", index=False)
    summarize(per_image, ["detector", "version", "condition"]).to_csv(
        C.RESULTS_DIR / "summary_by_condition.csv", index=False)
    write_run_info(len(images))

    pd.set_option("display.width", 200)
    print("\n" + summary.to_string(index=False))
    print(f"\nSonuçlar: {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()