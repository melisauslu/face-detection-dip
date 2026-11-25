"""
Yüz tespiti deneme arayüzü (canlı gösterim için).

    python src/arayuz.py

Yapabilecekleriniz:
  - "Fotoğraf Aç" ile herhangi bir fotoğrafı yükleyin; "<" ve ">" ile aynı klasördeki
    diğer fotoğraflara geçin.
  - Dedektörü (Haar / YOLO / ikisi) ve görüntü sürümünü (ham, parlaklık/kontrast,
    histogram eşitleme, CLAHE) seçin.
  - Kaydırıcılarla parametreleri değiştirin; sonuç otomatik yenilenir.
  - "Varsayılan ayarlar" config.py'deki (rapordaki) değerlere geri döner.
  - Fotoğraf data/images içindeyse referans kutular da çizilir ve TP / FP / FN,
    Precision, Recall, F1 hesaplanır.

Not: Arayüzdeki ayarlar yalnızca arayüz açıkken geçerlidir; config.py DEĞİŞMEZ,
rapordaki deney sonuçları etkilenmez.
"""
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import config as C
from dataset import IMAGE_EXTS, read_labels
from detectors import HaarDetector, YoloFaceDetector
from enhance import _apply_on_luminance, brightness_contrast, histogram_equalization
from metrics import match, prf

VERSIONS = {"ham": "Ham", "parlaklik_kontrast": "Parlaklık / kontrast",
            "hist_esitleme": "Histogram eşitleme", "clahe": "CLAHE"}
# Çizim renkleri (BGR) - run_experiments.py ile aynı anlam
GREEN, BLUE, RED, ORANGE = (0, 200, 0), (255, 120, 0), (0, 0, 255), (0, 165, 255)


# ------------------------------------------------------------ yardımcılar
def imread_any(path: Path):
    """Türkçe karakterli Windows yollarında da çalışan okuma (cv2.imread çalışmaz)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_any(path: Path, img) -> bool:
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if ok:
        buf.tofile(str(path))
    return ok


def enhance(img, version, p):
    """Seçilen sürümü arayüzdeki parametrelerle uygular."""
    if version == "parlaklik_kontrast":
        return brightness_contrast(img, p["alpha"], p["beta"])
    if version == "hist_esitleme":
        return histogram_equalization(img)          # elle yazılan fonksiyon
    if version == "clahe":
        op = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=(p["tile"], p["tile"]))
        return _apply_on_luminance(img, op.apply)
    return img                                       # ham


def draw_panel(img, title, preds, gts):
    """gts varsa: yeşil=referans, mavi=TP, kırmızı=FP, turuncu=FN. Yoksa tüm tahminler yeşil."""
    out = img.copy()
    t = max(2, round(max(img.shape[:2]) / 500))
    info = {"pred": len(preds)}
    if gts is None:
        for b in preds:
            cv2.rectangle(out, b[:2], b[2:], GREEN, t)
    else:
        matches, un_p, un_g = match(preds, gts, C.IOU_THRESHOLD)
        for g in gts:
            cv2.rectangle(out, g[:2], g[2:], GREEN, t)
        for j in un_g:
            cv2.rectangle(out, gts[j][:2], gts[j][2:], ORANGE, t * 2)
        for i, _, _ in matches:
            cv2.rectangle(out, preds[i][:2], preds[i][2:], BLUE, t)
        for i in un_p:
            cv2.rectangle(out, preds[i][:2], preds[i][2:], RED, t)
        info.update(gt=len(gts), TP=len(matches), FP=len(un_p), FN=len(un_g))
    scale = max(0.6, max(img.shape[:2]) / 1400)
    cv2.putText(out, title, (10, int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(out, title, (10, int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return out, info


# ------------------------------------------------------------------ arayüz
class App:
    def __init__(self, root):
        self.root = root
        root.title("Yüz Tespiti - Haar ve YOLO Deneme Arayüzü")
        # Pencere ekrandan büyük olmasın (ör. 1366x768 dizüstü ekranlar)
        w = min(1400, root.winfo_screenwidth() - 40)
        h = min(850, root.winfo_screenheight() - 80)
        root.geometry(f"{w}x{h}+10+10")
        self.img = None            # yüklenen (küçültülmüş) görüntü, BGR
        self.path = None
        self.gts = None
        self.result = None         # son sonuç görüntüsü (BGR)
        self.haar = self.yolo = None
        self._job = None
        self.files, self.idx = [], 0   # gezilebilen fotoğraf listesi
        # ← → tuşları: fotoğraf değiştir (kaydırıcı seçiliyken kaydırıcıyı oynatır, fotoğrafı değil)
        root.bind("<Left>", lambda e: None if isinstance(e.widget, tk.Scale) else self.step(-1))
        root.bind("<Right>", lambda e: None if isinstance(e.widget, tk.Scale) else self.step(1))
        self._build_ui()
        self.status.set("Modeller yükleniyor, lütfen bekleyin...")
        root.after(100, self._load_models)

    # ---------- arayüz parçaları
    def _build_ui(self):
        left = ttk.Frame(self.root, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.root, padding=8)
        right.pack(side="left", fill="both", expand=True)

        # Dosya
        f = ttk.LabelFrame(left, text="Fotoğraf", padding=6)
        f.pack(fill="x", pady=4)
        ttk.Button(f, text="Fotoğraf Aç...", command=self.open_file).pack(fill="x")
        nav = ttk.Frame(f)
        nav.pack(fill="x", pady=(4, 0))
        ttk.Button(nav, text="<  Önceki", command=lambda: self.step(-1)).pack(side="left", expand=True, fill="x")
        ttk.Button(nav, text="Sonraki  >", command=lambda: self.step(1)).pack(side="left", expand=True, fill="x")
        ttk.Button(f, text="Sonucu Kaydet...", command=self.save).pack(fill="x", pady=(4, 0))

        # Dedektör
        f = ttk.LabelFrame(left, text="Dedektör", padding=6)
        f.pack(fill="x", pady=4)
        self.det = tk.StringVar(value="ikisi")
        for val, txt in [("ikisi", "İkisi (yan yana)"), ("haar", "Haar Cascade"), ("yolo", "YOLOv11n-face")]:
            ttk.Radiobutton(f, text=txt, value=val, variable=self.det, command=self.schedule).pack(anchor="w")

        # Sürüm
        f = ttk.LabelFrame(left, text="Görüntü sürümü", padding=6)
        f.pack(fill="x", pady=4)
        self.version = tk.StringVar(value="ham")
        for val, txt in VERSIONS.items():
            ttk.Radiobutton(f, text=txt, value=val, variable=self.version, command=self.schedule).pack(anchor="w")

        # Parametreler: küçük ekranlara sığması için sekmeler halinde
        self.vars = {}
        tabs = ttk.Notebook(left)
        tabs.pack(fill="x", pady=4)
        f = ttk.Frame(tabs, padding=6)
        tabs.add(f, text="Haar")
        self._slider(f, "scale", "scaleFactor", 1.02, 1.5, 0.01, C.HAAR_PARAMS["scaleFactor"])
        self._slider(f, "neighbors", "minNeighbors", 1, 15, 1, C.HAAR_PARAMS["minNeighbors"])
        self._slider(f, "minsize", "minSize (px)", 10, 120, 2, C.HAAR_PARAMS["minSize"][0])

        f = ttk.Frame(tabs, padding=6)
        tabs.add(f, text="YOLO")
        self._slider(f, "conf", "conf (güven eşiği)", 0.05, 0.95, 0.05, C.YOLO_PARAMS["conf"])
        self._slider(f, "nms", "NMS IoU", 0.1, 0.9, 0.05, C.YOLO_PARAMS["iou"])

        f = ttk.Frame(tabs, padding=6)
        tabs.add(f, text="İyileştirme")
        self._slider(f, "alpha", "Kontrast α", 0.5, 3.0, 0.1, C.BC_ALPHA)
        self._slider(f, "beta", "Parlaklık β", -100, 100, 5, C.BC_BETA)
        self._slider(f, "clip", "CLAHE clipLimit", 0.5, 8.0, 0.5, C.CLAHE_CLIP_LIMIT)
        self._slider(f, "tile", "CLAHE karo (n×n)", 2, 16, 1, C.CLAHE_TILE_GRID[0])

        ttk.Button(left, text="Varsayılan ayarlar (rapordaki)", command=self.reset).pack(fill="x", pady=6)

        # Sağ taraf: görüntü + bilgi
        self.canvas = tk.Label(right, background="#222")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._show())
        self.info = tk.Text(right, height=6, font=("Consolas", 11))
        self.info.pack(fill="x", pady=(6, 0))
        self.status = tk.StringVar()
        ttk.Label(right, textvariable=self.status).pack(anchor="w")

    def _slider(self, parent, key, label, lo, hi, step, default):
        is_int = float(step).is_integer() and float(lo).is_integer()
        var = tk.IntVar(value=int(default)) if is_int else tk.DoubleVar(value=float(default))
        self.vars[key] = (var, default)
        row = ttk.Frame(parent)
        row.pack(fill="x")
        ttk.Label(row, text=label, width=17).pack(side="left")
        tk.Scale(row, from_=lo, to=hi, resolution=step, orient="horizontal", variable=var,
                 length=170, command=lambda _v: self.schedule()).pack(side="left")

    def p(self, key):
        return self.vars[key][0].get()

    # ---------- modeller
    def _load_models(self):
        try:
            self.haar = HaarDetector(dict(C.HAAR_PARAMS))
            self.yolo = YoloFaceDetector(dict(C.YOLO_PARAMS))
        except Exception as e:                       # model dosyası yoksa vb.
            messagebox.showerror("Model yüklenemedi", str(e))
            self.status.set(f"HATA: {e}")
            return
        self.status.set("Hazır. 'Fotoğraf Aç...' ile bir fotoğraf seçin.")
        self.schedule()

    # ---------- dosya işlemleri
    def open_file(self):
        """Bir veya birden fazla fotoğraf seçilebilir (Ctrl / Shift ile)."""
        start = C.IMAGES_DIR if C.IMAGES_DIR.exists() else C.ROOT
        names = filedialog.askopenfilenames(initialdir=start, title="Fotoğraf seçin (birden fazla seçebilirsiniz)",
                                            filetypes=[("Görüntüler", "*.jpg *.jpeg *.png *.bmp *.JPG *.JPEG *.PNG"),
                                                       ("Tümü", "*.*")])
        if not names:
            return
        chosen = [Path(n) for n in self.root.tk.splitlist(names)]
        if len(chosen) > 1:
            self.files = sorted(chosen, key=lambda p: p.name.lower())
            self.idx = self.files.index(chosen[0]) if chosen[0] in self.files else 0
        else:                                   # tek fotoğraf: klasördeki diğerleri arasında gezilir
            self.files = self._folder_images(chosen[0].parent) or chosen
            same = [i for i, p in enumerate(self.files) if p.name.lower() == chosen[0].name.lower()]
            self.idx = same[0] if same else 0
        self.load(self.files[self.idx])

    @staticmethod
    def _folder_images(folder: Path):
        exts = {e.lower() for e in IMAGE_EXTS} | {".bmp"}
        return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts),
                      key=lambda p: p.name.lower())

    def load(self, path: Path):
        img = imread_any(path)
        if img is None:
            messagebox.showerror("Okunamadı", f"Görüntü okunamadı:\n{path}\n(HEIC ise JPG'ye çevirin.)")
            return
        s = min(1.0, C.MAX_SIDE / max(img.shape[:2]))      # deneylerle aynı boyut kuralı
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        self.img, self.path = img, path
        # Referans kutular yalnızca veri kümesindeki (data/images) fotoğraflar için kullanılır
        in_dataset = path.resolve().parent == C.IMAGES_DIR.resolve()
        self.gts = read_labels(path) if in_dataset else None
        self.schedule()

    def step(self, d):
        """Seçilen fotoğraflar (veya klasördekiler) arasında önceki / sonraki."""
        if not self.files:
            return
        self.idx = (self.idx + d) % len(self.files)
        self.load(self.files[self.idx])

    def save(self):
        if self.result is None:
            return
        C.RESULTS_DIR.mkdir(exist_ok=True)
        default = f"arayuz_{self.path.stem}_{self.version.get()}.png"
        name = filedialog.asksaveasfilename(initialdir=C.RESULTS_DIR, initialfile=default,
                                            defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPG", "*.jpg")])
        if name and imwrite_any(Path(name), self.result):
            self.status.set(f"Kaydedildi: {name}")

    def reset(self):
        for var, default in self.vars.values():
            var.set(default)
        self.schedule()

    # ---------- çalıştırma
    def schedule(self):
        """Kaydırıcı sürüklenirken her adımda değil, durunca bir kez çalıştır."""
        if self._job:
            self.root.after_cancel(self._job)
        self._job = self.root.after(250, self.run)

    def run(self):
        self._job = None
        if self.img is None or self.haar is None:
            return
        self.status.set("Çalışıyor...")
        self.root.update_idletasks()

        params = {k: self.p(k) for k in ("alpha", "beta", "clip", "tile")}
        version = self.version.get()
        t0 = time.perf_counter()
        enhanced = enhance(self.img, version, params)
        enh_ms = (time.perf_counter() - t0) * 1000

        self.haar.params = {"scaleFactor": self.p("scale"), "minNeighbors": self.p("neighbors"),
                            "minSize": (self.p("minsize"), self.p("minsize"))}
        self.yolo.params = {"conf": self.p("conf"), "iou": self.p("nms"), "imgsz": C.YOLO_PARAMS["imgsz"]}
        chosen = {"ikisi": [self.haar, self.yolo], "haar": [self.haar], "yolo": [self.yolo]}[self.det.get()]

        counter = f"[{self.idx + 1}/{len(self.files)}]  " if self.files else ""
        panels, lines = [], [f"{counter}{self.path.name}  |  {VERSIONS[version]}  |  iyileştirme {enh_ms:.0f} ms"]
        for det in chosen:
            t0 = time.perf_counter()
            preds, _ = det.detect(enhanced)
            ms = (time.perf_counter() - t0) * 1000
            title = f"{det.name} | {VERSIONS[version]} | {len(preds)} yuz | {ms:.0f} ms"
            panel, info = draw_panel(enhanced, title.replace("ı", "i").replace("ş", "s").replace("ğ", "g"),
                                     preds, self.gts)
            panels.append(panel)
            line = f"{det.name:5s}: {len(preds):2d} yüz bulundu   çıkarım {ms:6.0f} ms"
            if self.gts is not None:
                pr, rc, f1 = prf(info["TP"], info["FP"], info["FN"])
                line += (f"   | gerçek {info['gt']}  TP {info['TP']}  FP {info['FP']}  FN {info['FN']}"
                         f"  P {pr:.2f}  R {rc:.2f}  F1 {f1:.2f}")
            lines.append(line)
        if self.gts is None:
            lines.append("(Referans etiket yok: yalnızca bulunan yüz sayısı gösterilir.)")
        else:
            lines.append("Yeşil: referans  Mavi: doğru (TP)  Kırmızı: yanlış (FP)  Turuncu: kaçırılan (FN)")

        if len(panels) == 2:
            sep = np.full((panels[0].shape[0], 12, 3), 255, np.uint8)
            self.result = np.hstack([panels[0], sep, panels[1]])
        else:
            self.result = panels[0]
        self.info.delete("1.0", "end")
        self.info.insert("end", "\n".join(lines))
        self.status.set("Hazır.")
        self._show()

    def _show(self):
        if self.result is None:
            return
        w, h = max(self.canvas.winfo_width(), 100), max(self.canvas.winfo_height(), 100)
        s = min(w / self.result.shape[1], h / self.result.shape[0])
        disp = cv2.resize(self.result, (max(1, int(self.result.shape[1] * s)), max(1, int(self.result.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)
        self._tk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
        self.canvas.configure(image=self._tk)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
