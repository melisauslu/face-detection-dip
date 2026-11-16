"""
Performans ölçümü.

IoU (Intersection over Union, kesişim / birleşim):
    IoU = (iki kutunun ortak alanı) / (iki kutunun toplam kapladığı alan)
    1.0 = birebir aynı kutu, 0.0 = hiç çakışmıyor.

Bire bir eşleştirme (açgözlü / greedy):
    1. Her (tahmin, referans) çifti için IoU hesaplanır.
    2. Çiftler IoU'ya göre büyükten küçüğe sıralanır.
    3. Sırayla gezilir: IoU >= 0.50 ve iki kutu da henüz eşleşmemişse eşleştirilir.
    Böylece bir referans yüz en fazla bir tahminle, bir tahmin en fazla bir
    referans yüzle eşleşir (aynı yüze iki kutu çizilirse biri FP sayılır).

    TP (doğru pozitif)  = eşleşen tahmin sayısı
    FP (yanlış pozitif) = eşleşmeyen tahminler  (yüz olmayan yere kutu)
    FN (yanlış negatif) = eşleşmeyen referanslar (kaçırılan yüzler)

    Precision = TP / (TP + FP)   -> "bulduklarımın ne kadarı gerçekten yüz?"
    Recall    = TP / (TP + FN)   -> "gerçek yüzlerin ne kadarını buldum?"
    F1        = 2·P·R / (P + R)  -> ikisinin harmonik ortalaması

Sayma hatası:  |tahmin edilen yüz sayısı − gerçek yüz sayısı|
MAE = tüm görüntülerdeki sayma hatalarının ortalaması.
Not: Sayma doğru olsa bile kutular yanlış yerde olabilir (1 FP + 1 FN = hata 0).
Bu yüzden MAE ile F1 birlikte raporlanır.
"""


def iou(a, b) -> float:
    """İki kutunun IoU değeri. Kutular (x1, y1, x2, y2) formatında."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])     # kesişim dikdörtgeninin sol-üstü
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])     # kesişim dikdörtgeninin sağ-altı
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)   # çakışma yoksa 0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter                 # ortak alan iki kez sayılmasın
    return inter / union if union > 0 else 0.0


def match(preds, gts, thr: float):
    """Döndürür: (eşleşmeler [(pred_i, gt_i, iou)], eşleşmeyen tahminler, eşleşmeyen referanslar)"""
    pairs = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)),
        reverse=True,
    )
    used_p, used_g, matches = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break                      # liste sıralı: buradan sonrası da eşiğin altında
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matches.append((i, j, v))
    unmatched_p = [i for i in range(len(preds)) if i not in used_p]
    unmatched_g = [j for j in range(len(gts)) if j not in used_g]
    return matches, unmatched_p, unmatched_g


def prf(tp: int, fp: int, fn: int):
    """Precision, Recall, F1. Payda 0 ise 0 döner."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1