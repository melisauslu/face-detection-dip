"""
Referans kutu (ground truth) etiketleme aracı.

    python src/label_tool.py            # ilk etiketlenmemiş görüntüden başlar
    python src/label_tool.py --all      # baştan, tüm görüntüleri gezerek

Kontroller:
    Sol tık + sürükle : yüzün etrafına kutu çiz
    Sağ tık           : imlecin altındaki kutuyu sil
    u                 : son kutuyu geri al
    n / Boşluk / Enter: KAYDET ve sonraki görüntü
    b                 : KAYDET ve önceki görüntü
    q / Esc           : KAYDET ve çık

Kurallar (rapora da yazın):
  - Görünen HER yüz işaretlenir: yan dönük, yarısı örtülü, karanlıkta zor seçilen dahil.
  - Kutu alından çeneye, kulaktan kulağa uzanır; tüm görüntülerde aynı mantık.
  - Bir kişinin yüzü hiç görünmüyorsa (sadece saç/ense) işaretlenmez.
"""
import argparse

import cv2
import numpy as np

from dataset import list_images, read_labels, write_labels

WINDOW = "Etiketleme"
MAX_W, MAX_H = 1400, 850     # ekrana sığdırma boyutu
MIN_BOX = 6                  # bundan küçük kutular (yanlış tıklama) yok sayılır
BAR_H = 28                   # üstteki bilgi çubuğunun yüksekliği


class Labeler:
    def __init__(self, image_path):
        self.path = image_path
        self.img = cv2.imread(str(image_path))
        h, w = self.img.shape[:2]
        self.scale = min(1.0, MAX_W / w, MAX_H / h)
        self.view = cv2.resize(self.img, (round(w * self.scale), round(h * self.scale)))
        self.boxes = list(read_labels(image_path) or [])   # orijinal koordinatlarda
        self.start = None
        self.current = None

    # ekran koordinatı <-> orijinal görüntü koordinatı
    def to_orig(self, x, y):
        h, w = self.img.shape[:2]
        return min(w - 1, max(0, round(x / self.scale))), min(h - 1, max(0, round(y / self.scale)))

    def to_view(self, box):
        return tuple(round(v * self.scale) for v in box)

    def on_mouse(self, event, x, y, flags, _):
        y -= BAR_H                                # bilgi çubuğunu hesaba kat
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start, self.current = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.start:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start:
            (x0, y0), (x1, y1) = self.to_orig(*self.start), self.to_orig(x, y)
            box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            if box[2] - box[0] >= MIN_BOX and box[3] - box[1] >= MIN_BOX:
                self.boxes.append(box)
            self.start = self.current = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            ox, oy = self.to_orig(x, y)
            inside = [b for b in self.boxes if b[0] <= ox <= b[2] and b[1] <= oy <= b[3]]
            if inside:
                self.boxes.remove(min(inside, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))

    def render(self, idx, total):
        canvas = self.view.copy()
        for i, box in enumerate(self.boxes, 1):
            x1, y1, x2, y2 = self.to_view(box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(canvas, str(i), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if self.start and self.current:
            cv2.rectangle(canvas, self.start, self.current, (0, 255, 255), 1)
        bar = np.zeros((BAR_H, canvas.shape[1], 3), np.uint8)
        text = f"[{idx + 1}/{total}] {self.path.name} | yuz: {len(self.boxes)} | n:sonraki b:onceki u:geri al sag-tik:sil q:cik"
        cv2.putText(bar, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return np.vstack([bar, canvas])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="baştan başla")
    args = parser.parse_args()

    images = list_images()
    if not images:
        print("data/images boş. Önce: python src/prepare_dataset.py")
        return
    idx = 0
    if not args.all:
        unlabeled = [i for i, p in enumerate(images) if read_labels(p) is None]
        idx = unlabeled[0] if unlabeled else 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    key = None
    while 0 <= idx < len(images):
        lab = Labeler(images[idx])
        cv2.setMouseCallback(WINDOW, lab.on_mouse)
        while True:
            cv2.imshow(WINDOW, lab.render(idx, len(images)))
            key = cv2.waitKey(20) & 0xFF
            if key == ord("u") and lab.boxes:
                lab.boxes.pop()
            elif key in (ord("n"), ord(" "), 13, ord("b"), ord("q"), 27):
                write_labels(lab.path, lab.boxes)
                print(f"kaydedildi: {lab.path.name} -> {len(lab.boxes)} yüz")
                break
        if key in (ord("q"), 27):
            break
        idx = max(idx + (-1 if key == ord("b") else 1), 0)
    cv2.destroyAllWindows()

    labeled = [p for p in images if read_labels(p) is not None]
    total_faces = sum(len(read_labels(p)) for p in labeled)
    print(f"\n{len(labeled)}/{len(images)} görüntü etiketli, toplam {total_faces} yüz.")


if __name__ == "__main__":
    main()