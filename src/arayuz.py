"""
Yüz tespiti deneme arayüzü (canlı gösterim için).

    python src/arayuz.py

Yapabilecekleriniz:
  - Fotoğrafları (bir veya birden fazla, ya da bir klasörü) pencereye SÜRÜKLEYİP BIRAKIN
    veya "Fotoğraf Aç" ile seçin. "<" ">" düğmeleri ya da ← → tuşlarıyla gezinin.
  - Dedektörü (Haar / YOLO / ikisi) ve görüntü sürümünü (ham, parlaklık/kontrast,
    histogram eşitleme, CLAHE) seçin.
  - Kaydırıcılarla parametreleri değiştirin; sonuç otomatik yenilenir.
  - "Varsayılan ayarlar" config.py'deki (rapordaki) değerlere geri döner.
  - Fotoğraf data/images içindeyse referans kutular da çizilir ve TP / FP / FN,
    Precision, Recall, F1 hesaplanır.

Sürükle-bırak için:  pip install tkinterdnd2   (yoksa arayüz yine çalışır, yalnızca
"Fotoğraf Aç" düğmesi kullanılır).

Not: Arayüzdeki ayarlar yalnızca arayüz açıkken geçerlidir; config.py DEĞİŞMEZ,
rapordaki deney sonuçları etkilenmez.
"""
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import config as C
from dataset import IMAGE_EXTS, read_labels
from detectors import HaarDetector, YoloFaceDetector
from enhance import _apply_on_luminance, brightness_contrast, histogram_equalization
from metrics import match, prf

try:                                    # sürükle-bırak (isteğe bağlı paket)
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    TkinterDnD = None

VERSIONS = {"ham": "Ham", "parlaklik_kontrast": "Parlaklık / kontrast",
            "hist_esitleme": "Histogram eşitleme", "clahe": "CLAHE"}
DETECTOR_NAMES = {"Haar": "Haar Cascade", "YOLO": "YOLOv11n-face"}

# ---- Renk paleti (pembe - beyaz)
PINK = "#D63384"          # ana renk
PINK_DARK = "#A61E5E"     # üzerine gelince / basılı
PINK_LIGHT = "#FCE4EF"    # açık pembe yüzeyler
PINK_SOFT = "#F7C6DC"     # kenarlıklar
BG = "#FFF6FA"            # pencere arka planı
WHITE = "#FFFFFF"
TEXT = "#3A2B33"
MUTED = "#8C7480"

# Görüntü üzerindeki kutular (BGR) - run_experiments.py ile aynı anlam
GREEN, BLUE, RED, ORANGE = (0, 200, 0), (255, 120, 0), (0, 0, 255), (0, 165, 255)
PINK_BGR = (132, 51, 214)
TR_ASCII = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC")   # cv2.putText Türkçe harf yazamaz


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


# Arayüzün açabildiği uzantılar (JFIF = JPEG'in farklı uzantılı hali; OpenCV hepsini okur)
UI_EXTS = {e.lower() for e in IMAGE_EXTS} | {".jfif", ".jpe", ".bmp", ".webp"}


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in UI_EXTS


def folder_images(folder: Path):
    return sorted((p for p in folder.iterdir() if is_image(p)), key=lambda p: p.name.lower())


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
    """gts varsa: yeşil=referans, mavi=TP, kırmızı=FP, turuncu=FN. Yoksa bulunan yüzler pembe."""
    out = img.copy()
    t = max(2, round(max(img.shape[:2]) / 500))
    info = {"pred": len(preds)}
    if gts is None:
        for b in preds:
            cv2.rectangle(out, b[:2], b[2:], PINK_BGR, t)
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
    # Üstte pembe başlık şeridi
    scale = max(0.7, max(img.shape[:2]) / 1100)
    bar = int(40 * scale)
    cv2.rectangle(out, (0, 0), (out.shape[1], bar), PINK_BGR, -1)
    cv2.putText(out, title.translate(TR_ASCII), (12, int(bar * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
    return out, info


# ------------------------------------------------------------------ arayüz
class App:
    def __init__(self, root, dnd=False):
        self.root, self.dnd = root, dnd
        root.title("Yüz Tespiti · Haar ve YOLO Deneme Arayüzü")
        root.configure(bg=BG)
        w = min(1440, root.winfo_screenwidth() - 40)        # ekrandan büyük olmasın
        h = min(880, root.winfo_screenheight() - 80)
        root.geometry(f"{w}x{h}+10+10")
        root.minsize(1000, 620)

        self.img = self.path = self.gts = self.result = None
        self.haar = self.yolo = None
        self._job = None
        self.files, self.idx = [], 0
        self.last_lines = []           # son sonucun metin özeti
        self._fonts()
        self._styles()
        self._build_ui()
        # ← → tuşları: fotoğraf değiştir (kaydırıcı seçiliyken kaydırıcıyı oynatır)
        root.bind("<Left>", lambda e: None if isinstance(e.widget, ttk.Scale) else self.step(-1))
        root.bind("<Right>", lambda e: None if isinstance(e.widget, ttk.Scale) else self.step(1))
        self.status.set("Modeller yükleniyor, lütfen bekleyin...")
        root.after(100, self._load_models)

    # ---------- görünüm
    def _fonts(self):
        fam = "Segoe UI" if "Segoe UI" in tkfont.families() else "DejaVu Sans"
        self.f = {k: (fam, s, wgt) for k, (s, wgt) in {
            "title": (16, "bold"), "sub": (10, "normal"), "head": (10, "bold"), "body": (10, "normal"),
            "small": (9, "normal"), "smallb": (9, "bold"), "big": (22, "bold"), "drop": (15, "bold"),
        }.items()}

    def _styles(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", background=WHITE, foreground=TEXT, font=self.f["body"])
        s.configure("Card.TFrame", background=WHITE)
        s.configure("Pink.TButton", background=PINK, foreground=WHITE, font=self.f["head"],
                    borderwidth=0, focusthickness=0, padding=(10, 8))
        s.map("Pink.TButton", background=[("pressed", PINK_DARK), ("active", PINK_DARK)])
        s.configure("Ghost.TButton", background=PINK_LIGHT, foreground=PINK_DARK, font=self.f["body"],
                    borderwidth=0, focusthickness=0, padding=(10, 6))
        s.map("Ghost.TButton", background=[("pressed", PINK_SOFT), ("active", PINK_SOFT)])
        # Seçim düğmeleri (dedektör / sürüm)
        s.configure("Seg.Toolbutton", background=PINK_LIGHT, foreground=TEXT, font=self.f["body"],
                    borderwidth=0, padding=(6, 7), anchor="center")
        s.map("Seg.Toolbutton", background=[("selected", PINK), ("active", PINK_SOFT)],
              foreground=[("selected", WHITE)])
        # Sekmeler
        s.configure("Pink.TNotebook", background=WHITE, borderwidth=1, tabmargins=(0, 0, 0, 0),
                    bordercolor=PINK_SOFT, lightcolor=WHITE, darkcolor=WHITE)
        s.configure("Pink.TNotebook.Tab", background=PINK_LIGHT, foreground=TEXT, padding=(12, 5),
                    borderwidth=0, font=self.f["body"], bordercolor=PINK_SOFT, lightcolor=PINK_LIGHT,
                    darkcolor=PINK_LIGHT)
        s.map("Pink.TNotebook.Tab", background=[("selected", PINK)], foreground=[("selected", WHITE)],
              lightcolor=[("selected", PINK)], darkcolor=[("selected", PINK)])
        # Kaydırıcılar
        s.configure("Pink.Horizontal.TScale", background=PINK, troughcolor=PINK_LIGHT,
                    bordercolor=PINK_SOFT, lightcolor=PINK, darkcolor=PINK_DARK, sliderthickness=14)

    def _section(self, parent, title):
        tk.Label(parent, text=title.upper(), bg=WHITE, fg=PINK, font=self.f["smallb"]).pack(
            anchor="w", pady=(12, 4))

    def _build_ui(self):
        # Başlık çubuğu
        header = tk.Frame(self.root, bg=PINK, height=56)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="Yüz Tespiti Deneme Arayüzü", bg=PINK, fg=WHITE,
                 font=self.f["title"]).pack(side="left", padx=(18, 10))
        tk.Label(header, text="Haar Cascade  ·  YOLOv11n-face  ·  Görüntü iyileştirme", bg=PINK,
                 fg=PINK_LIGHT, font=self.f["sub"]).pack(side="left", pady=(4, 0))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=12)

        # ---- Sol panel
        side = tk.Frame(body, bg=WHITE, highlightthickness=1, highlightbackground=PINK_SOFT, padx=14, pady=4)
        side.pack(side="left", fill="y")
        side.configure(width=300)

        self._section(side, "Fotoğraf")
        ttk.Button(side, text="Fotoğraf Aç…", style="Pink.TButton", command=self.open_file).pack(fill="x")
        nav = tk.Frame(side, bg=WHITE)
        nav.pack(fill="x", pady=(6, 0))
        ttk.Button(nav, text="‹  Önceki", style="Ghost.TButton", command=lambda: self.step(-1)).pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(nav, text="Sonraki  ›", style="Ghost.TButton", command=lambda: self.step(1)).pack(
            side="left", expand=True, fill="x", padx=(3, 0))
        ttk.Button(side, text="Sonucu Kaydet…", style="Ghost.TButton", command=self.save).pack(fill="x", pady=(6, 0))

        self._section(side, "Dedektör")
        self.det = tk.StringVar(value="ikisi")
        row = tk.Frame(side, bg=WHITE)
        row.pack(fill="x")
        for i, (val, txt) in enumerate([("ikisi", "İkisi"), ("haar", "Haar"), ("yolo", "YOLO")]):
            ttk.Radiobutton(row, text=txt, value=val, variable=self.det, style="Seg.Toolbutton",
                            command=self.schedule).grid(row=0, column=i, sticky="ew", padx=1)
            row.columnconfigure(i, weight=1)

        self._section(side, "Görüntü sürümü")
        self.version = tk.StringVar(value="ham")
        grid = tk.Frame(side, bg=WHITE)
        grid.pack(fill="x")
        for i, (val, txt) in enumerate(VERSIONS.items()):
            ttk.Radiobutton(grid, text=txt, value=val, variable=self.version, style="Seg.Toolbutton",
                            command=self.schedule).grid(row=i // 2, column=i % 2, sticky="ew", padx=1, pady=1)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        self._section(side, "Ayarlar")
        self.vars = {}
        tabs = ttk.Notebook(side, style="Pink.TNotebook")
        tabs.pack(fill="x")
        f = ttk.Frame(tabs, style="Card.TFrame", padding=(2, 6))
        tabs.add(f, text="Haar")
        self._slider(f, "scale", "scaleFactor", 1.02, 1.5, 0.01, C.HAAR_PARAMS["scaleFactor"])
        self._slider(f, "neighbors", "minNeighbors", 1, 15, 1, C.HAAR_PARAMS["minNeighbors"])
        self._slider(f, "minsize", "minSize (piksel)", 10, 120, 2, C.HAAR_PARAMS["minSize"][0])
        f = ttk.Frame(tabs, style="Card.TFrame", padding=(2, 6))
        tabs.add(f, text="YOLO")
        self._slider(f, "conf", "conf (güven eşiği)", 0.05, 0.95, 0.05, C.YOLO_PARAMS["conf"])
        self._slider(f, "nms", "NMS IoU", 0.1, 0.9, 0.05, C.YOLO_PARAMS["iou"])
        f = ttk.Frame(tabs, style="Card.TFrame", padding=(2, 6))
        tabs.add(f, text="İyileştirme")
        self._slider(f, "alpha", "Kontrast α", 0.5, 3.0, 0.1, C.BC_ALPHA)
        self._slider(f, "beta", "Parlaklık β", -100, 100, 5, C.BC_BETA)
        self._slider(f, "clip", "CLAHE clipLimit", 0.5, 8.0, 0.5, C.CLAHE_CLIP_LIMIT)
        self._slider(f, "tile", "CLAHE karo (n×n)", 2, 16, 1, C.CLAHE_TILE_GRID[0])
        ttk.Button(side, text="↺  Varsayılan ayarlar (rapordaki)", style="Ghost.TButton",
                   command=self.reset).pack(fill="x", pady=(10, 10))

        # ---- Sağ taraf: görüntü + sonuç kartları
        main = tk.Frame(body, bg=BG)
        main.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self.canvas = tk.Canvas(main, bg=WHITE, highlightthickness=1, highlightbackground=PINK_SOFT)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._show())
        self.cards = tk.Frame(main, bg=BG)
        self.cards.pack(fill="x", pady=(10, 0))
        self.legend = tk.Label(main, bg=BG, fg=MUTED, font=self.f["small"], anchor="w")
        self.legend.pack(fill="x", pady=(4, 0))

        # Durum çubuğu
        self.status = tk.StringVar()
        tk.Label(self.root, textvariable=self.status, bg=PINK_LIGHT, fg=PINK_DARK, font=self.f["small"],
                 anchor="w", padx=12, pady=3).pack(fill="x", side="bottom")

        # Sürükle-bırak
        if self.dnd:
            for w in (self.canvas, self.root):
                w.drop_target_register(DND_FILES)
                w.dnd_bind("<<Drop>>", self.on_drop)
            self.canvas.dnd_bind("<<DropEnter>>", lambda e: self._hover(True))
            self.canvas.dnd_bind("<<DropLeave>>", lambda e: self._hover(False))
        self._hovering = False

    def _slider(self, parent, key, label, lo, hi, step, default):
        is_int = float(step).is_integer() and float(lo).is_integer()
        digits = 0 if is_int else len(str(step).split(".")[1])
        var = tk.DoubleVar(value=float(default))
        self.vars[key] = (var, default, is_int)
        row = tk.Frame(parent, bg=WHITE)
        row.pack(fill="x", pady=(6, 0))
        tk.Label(row, text=label, bg=WHITE, fg=TEXT, font=self.f["small"]).pack(side="left")
        value = tk.Label(row, bg=WHITE, fg=PINK, font=self.f["smallb"])
        value.pack(side="right")

        def show(*_):
            value.config(text=f"{var.get():.{digits}f}")

        def moved(v):
            v = lo + round((float(v) - lo) / step) * step        # adıma yuvarla
            var.set(round(min(max(v, lo), hi), 4))
            self.schedule()

        ttk.Scale(parent, from_=lo, to=hi, variable=var, command=moved,
                  style="Pink.Horizontal.TScale").pack(fill="x", pady=(2, 0))
        var.trace_add("write", show)
        show()

    def p(self, key):
        var, _, is_int = self.vars[key]
        return int(round(var.get())) if is_int else round(var.get(), 4)

    # ---------- modeller
    def _load_models(self):
        try:
            self.haar = HaarDetector(dict(C.HAAR_PARAMS))
            self.yolo = YoloFaceDetector(dict(C.YOLO_PARAMS))
        except Exception as e:                       # model dosyası yoksa vb.
            messagebox.showerror("Model yüklenemedi", str(e))
            self.status.set(f"HATA: {e}")
            return
        hint = "sürükleyip bırakın veya 'Fotoğraf Aç' ile seçin" if self.dnd else "'Fotoğraf Aç' ile seçin"
        self.status.set(f"Hazır. Fotoğrafları {hint}.")
        self._show()
        self.schedule()

    # ---------- dosya işlemleri
    def open_file(self):
        """Bir veya birden fazla fotoğraf seçilebilir (Ctrl / Shift ile)."""
        start = C.IMAGES_DIR if C.IMAGES_DIR.exists() else C.ROOT
        names = filedialog.askopenfilenames(initialdir=start, title="Fotoğraf seçin (birden fazla seçebilirsiniz)",
                                            filetypes=[("Görüntüler", "*.jpg *.jpeg *.jfif *.jpe *.png *.bmp *.webp "
                                                                     "*.JPG *.JPEG *.JFIF *.PNG *.WEBP"),
                                                       ("Tümü", "*.*")])
        if names:
            self.set_files([Path(n) for n in self.root.tk.splitlist(names)])

    def on_drop(self, event):
        """Sürükle-bırak: dosyalar ve/veya klasörler."""
        self._hover(False)
        paths = []
        for n in self.root.tk.splitlist(event.data):
            p = Path(n)
            paths += folder_images(p) if p.is_dir() else ([p] if is_image(p) else [])
        if not paths:
            messagebox.showwarning("Desteklenmeyen dosya", "Lütfen JPG / JFIF / PNG / BMP / WEBP fotoğraf veya klasör bırakın.")
            return
        self.set_files(paths)
        return event.action

    def set_files(self, chosen):
        if len(chosen) > 1:                      # birden fazla: yalnızca seçilenler arasında gezilir
            self.files = sorted(chosen, key=lambda p: p.name.lower())
            self.idx = 0
        else:                                    # tek fotoğraf: klasördeki diğerleri arasında gezilir
            self.files = folder_images(chosen[0].parent) or chosen
            same = [i for i, p in enumerate(self.files) if p.name.lower() == chosen[0].name.lower()]
            self.idx = same[0] if same else 0
        self.load(self.files[self.idx])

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
        for var, default, _ in self.vars.values():
            var.set(float(default))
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
        self.status.set("Çalışıyor…")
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

        counter = f"{self.idx + 1} / {len(self.files)}" if self.files else ""
        results, panels = [], []
        self.last_lines = [f"[{counter}] {self.path.name} | {VERSIONS[version]} | iyileştirme {enh_ms:.0f} ms"]
        for det in chosen:
            t0 = time.perf_counter()
            preds, _ = det.detect(enhanced)
            ms = (time.perf_counter() - t0) * 1000
            panel, info = draw_panel(enhanced, f"{DETECTOR_NAMES[det.name]}  |  {VERSIONS[version]}  |  "
                                               f"{len(preds)} yuz  |  {ms:.0f} ms", preds, self.gts)
            panels.append(panel)
            info.update(name=det.name, ms=ms)
            if self.gts is not None:
                info["P"], info["R"], info["F1"] = prf(info["TP"], info["FP"], info["FN"])
            results.append(info)
            line = f"{det.name}: {len(preds)} yüz, {ms:.0f} ms"
            if self.gts is not None:
                line += (f" | gerçek {info['gt']} TP {info['TP']} FP {info['FP']} FN {info['FN']} "
                         f"F1 {info['F1']:.2f}")
            self.last_lines.append(line)

        if len(panels) == 2:
            sep = np.full((panels[0].shape[0], 14, 3), 255, np.uint8)
            self.result = np.hstack([panels[0], sep, panels[1]])
        else:
            self.result = panels[0]
        self._cards(counter, version, enh_ms, results)
        self.status.set("Hazır.  ← → tuşlarıyla fotoğraflar arasında geçebilirsiniz.")
        self._show()

    # ---------- sonuç kartları
    def _card(self, title):
        c = tk.Frame(self.cards, bg=WHITE, highlightthickness=1, highlightbackground=PINK_SOFT, padx=14, pady=8)
        c.pack(side="left", fill="both", expand=True, padx=(0, 10))
        tk.Label(c, text=title.upper(), bg=WHITE, fg=PINK, font=self.f["smallb"]).pack(anchor="w")
        return c

    def _cards(self, counter, version, enh_ms, results):
        for w in self.cards.winfo_children():
            w.destroy()
        c = self._card(f"Fotoğraf  {counter}")
        tk.Label(c, text=self.path.name, bg=WHITE, fg=TEXT, font=self.f["head"]).pack(anchor="w", pady=(4, 0))
        tk.Label(c, text=f"{VERSIONS[version]}  ·  iyileştirme {enh_ms:.0f} ms", bg=WHITE, fg=MUTED,
                 font=self.f["small"]).pack(anchor="w")
        tk.Label(c, text="Referans etiket var" if self.gts is not None else "Referans etiket yok",
                 bg=WHITE, fg=MUTED, font=self.f["small"]).pack(anchor="w")
        for r in results:
            c = self._card(DETECTOR_NAMES[r["name"]])
            top = tk.Frame(c, bg=WHITE)
            top.pack(anchor="w")
            tk.Label(top, text=str(r["pred"]), bg=WHITE, fg=PINK, font=self.f["big"]).pack(side="left")
            tk.Label(top, text=f"  yüz   ·   {r['ms']:.0f} ms", bg=WHITE, fg=MUTED, font=self.f["body"]).pack(
                side="left", pady=(8, 0))
            if "TP" in r:
                tk.Label(c, text=f"Gerçek {r['gt']}   ·   TP {r['TP']}   FP {r['FP']}   FN {r['FN']}",
                         bg=WHITE, fg=TEXT, font=self.f["small"]).pack(anchor="w")
                tk.Label(c, text=f"Precision {r['P']:.2f}   Recall {r['R']:.2f}   F1 {r['F1']:.2f}",
                         bg=WHITE, fg=TEXT, font=self.f["smallb"]).pack(anchor="w")
        self.legend.config(text=("Yeşil: referans   ·   Mavi: doğru tespit (TP)   ·   Kırmızı: yanlış tespit (FP)"
                                 "   ·   Turuncu: kaçırılan yüz (FN)") if self.gts is not None
                           else "Pembe kutu: bulunan yüz   ·   Referans etiket olmadığı için yalnızca yüz sayısı gösterilir.")

    # ---------- çizim
    def _hover(self, on):
        self._hovering = on
        self.canvas.config(highlightbackground=PINK if on else PINK_SOFT, highlightthickness=3 if on else 1)
        if self.result is None:
            self._show()

    def _show(self):
        cv_ = self.canvas
        cv_.delete("all")
        w, h = max(cv_.winfo_width(), 100), max(cv_.winfo_height(), 100)
        if self.result is None:               # boş: bırakma alanı
            m = 28
            cv_.create_rectangle(m, m, w - m, h - m, outline=PINK if self._hovering else PINK_SOFT,
                                 dash=(8, 6), width=2, fill=PINK_LIGHT if self._hovering else BG)
            cx, cy = w // 2, h // 2
            cv_.create_oval(cx - 34, cy - 92, cx + 34, cy - 24, fill=PINK, outline="")
            cv_.create_text(cx, cy - 58, text="↓", fill=WHITE, font=(self.f["big"][0], 26, "bold"))
            main = "Fotoğrafları buraya sürükleyip bırakın" if self.dnd else "Başlamak için bir fotoğraf açın"
            cv_.create_text(cx, cy + 4, text=main, fill=TEXT, font=self.f["drop"])
            sub = ("veya soldaki 'Fotoğraf Aç' düğmesini kullanın" if self.dnd
                   else "Soldaki 'Fotoğraf Aç' düğmesini kullanın  (sürükle-bırak için: pip install tkinterdnd2)")
            cv_.create_text(cx, cy + 32, text=sub, fill=MUTED, font=self.f["body"])
            cv_.create_text(cx, cy + 56, text="JPG · JFIF · PNG · BMP · WEBP   —   birden fazla fotoğraf veya bir klasör",
                            fill=MUTED, font=self.f["small"])
            return
        pad = 10
        s = min((w - 2 * pad) / self.result.shape[1], (h - 2 * pad) / self.result.shape[0])
        size = (max(1, int(self.result.shape[1] * s)), max(1, int(self.result.shape[0] * s)))
        disp = cv2.resize(self.result, size, interpolation=cv2.INTER_AREA)
        self._tk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
        cv_.create_image(w // 2, h // 2, image=self._tk, anchor="center")


def main():
    dnd = False
    if TkinterDnD is not None:
        try:
            root = TkinterDnD.Tk()
            dnd = True
        except Exception:                 # tkdnd kitaplığı yüklenemezse sürükle-bırak olmadan devam
            root = tk.Tk()
    else:
        root = tk.Tk()
    App(root, dnd=dnd)
    root.mainloop()


if __name__ == "__main__":
    main()
