"""
Metrikleri elle yazılmış kutularla dener (fotoğraf gerekmez).
Senaryo:
  2 gerçek yüz var.
  "Haar" -> 1 yüzü doğru bulmuş, 1 boş yere kutu çizmiş, 1 yüzü kaçırmış.
  "YOLO" -> 2 yüzü de bulmuş.
"""
from config import IOU_THRESHOLD
from metrics import iou, match, prf

gts = [(620, 220, 725, 325),   # sağdaki yüz (önden)
       (355, 310, 440, 450)]   # ortadaki yüz (yandan)

scenarios = {
    "Haar": [(625, 222, 726, 324),    # sağdaki yüz - doğru
             (45, 365, 175, 495)],    # arka planda yanlış kutu
    "YOLO": [(612, 212, 712, 335),
             (357, 312, 442, 449)],
}

print("IoU örnekleri:")
print("  aynı kutu            :", iou((0, 0, 10, 10), (0, 0, 10, 10)))
print("  yarısı kaymış kutu   :", round(iou((0, 0, 10, 10), (5, 0, 15, 10)), 3))
print("  hiç çakışmayan kutu  :", iou((0, 0, 10, 10), (20, 20, 30, 30)))
print()

for name, preds in scenarios.items():
    matches, un_p, un_g = match(preds, gts, IOU_THRESHOLD)
    tp, fp, fn = len(matches), len(un_p), len(un_g)
    p, r, f1 = prf(tp, fp, fn)
    count_err = abs(len(preds) - len(gts))
    print(f"{name}: gerçek {len(gts)}, tahmin {len(preds)} -> sayma hatası {count_err}")
    print(f"      eşleşmeler (tahmin, gerçek, IoU): {[(i, j, round(v, 2)) for i, j, v in matches]}")
    print(f"      TP={tp} FP={fp} FN={fn}   Precision={p:.2f} Recall={r:.2f} F1={f1:.2f}\n")