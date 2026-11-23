import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path



STEPS = [
    ("Fotoğraf çekimi (data/raw)\nNormal ışık / Düşük ışık / Küçük yüz", "#dbe8f8"),
    ("Hazırlama (prepare_dataset.py)\nYön düzeltme, 1280 px, EXIF silme → data/images", "#dbe8f8"),
    ("Etiketleme (label_tool.py)\nReferans kutular → data/labels/*.txt", "#dbe8f8"),
    ("Görüntü iyileştirme (enhance.py)", "#fde3d6"),
    ("Yüz tespiti (detectors.py)", "#d4f0e5"),
    ("Değerlendirme (metrics.py)\nIoU ≥ 0,50 bire bir eşleştirme", "#fbecc8"),
    ("Sonuçlar (run_experiments.py → results/)\nTP, FP, FN, Precision, Recall, F1, MAE, süre", "#fbecc8"),
    ("Tablolar + şekiller (make_figures.py)\n→ Word raporu", "#eeeeee"),
]
BRANCH = {3: ["Ham", "Parlaklık /\nKontrast (elle)", "Histogram\nEşitleme (elle)", "CLAHE"],
          4: ["Haar Cascade\n(Viola-Jones)", "YOLOv11n-face"]}


def main():
    fig, ax = plt.subplots(figsize=(8, 12))
    ax.set_xlim(0, 10); ax.set_ylim(0, len(STEPS) * 1.5 + 0.5); ax.axis("off")
    y = len(STEPS) * 1.5
    for i, (text, color) in enumerate(STEPS):
        ax.add_patch(FancyBboxPatch((1.5, y - 0.45), 7, 0.9, boxstyle="round,pad=0.05",
                                    fc=color, ec="#555", lw=1))
        ax.text(5, y + (0.22 if i in BRANCH else 0), text, ha="center", va="center", fontsize=10)
        if i in BRANCH:
            items = BRANCH[i]
            w = 6.6 / len(items)
            for k, it in enumerate(items):
                ax.text(1.7 + w * (k + 0.5), y - 0.2, it, ha="center", va="center", fontsize=7.5,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888"))
        if i < len(STEPS) - 1:
            ax.annotate("", xy=(5, y - 1.0), xytext=(5, y - 0.5),
                        arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.4))
        y -= 1.5
    ax.text(9.3, 4 * 1.5 + 0.75, "4 yöntem\n× 2 dedektör\n= 8 deney\nher görüntüde",
            ha="center", va="center", fontsize=8, color="#444")
    ax.set_title("Akış Şeması — Zorlu Koşullarda Yüz Tespiti", fontsize=12)
    # Proje ana klasöründeki docs/ klasörüne kaydet (src/flowchart.py -> ../docs)
    out = Path(__file__).resolve().parent.parent / "docs" / "akis_semasi.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
