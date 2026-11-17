"""
Rapor için grafikleri üretir (run_experiments.py'den SONRA çalıştırın).

    python src/make_figures.py

results/figures/ altına:
    f1_by_version.png       dedektör x sürüm F1
    precision_recall.png    dedektör x sürüm precision ve recall
    mae_by_version.png      dedektör x sürüm sayma hatası (MAE)
    f1_by_condition.png     koşul bazında F1 (normal / düşük / küçük)
    fp_fn_haar.png          Haar'ın yanlış (FP) ve kaçırılan (FN) yüz sayıları
    timing.png              ortalama çıkarım ve uçtan uca süre
    quality_vs_f1.png       araştırma sorusu: görsel kalite göstergesi vs F1
results/vis/ altına:
    montage_Haar.jpg, montage_YOLO.jpg   her koşuldan bir örnek x 4 sürüm
"""
import cv2
import matplotlib

matplotlib.use("Agg")                 # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

FIG = C.RESULTS_DIR / "figures"
LABELS = {"ham": "Ham", "parlaklik_kontrast": "Parlaklık/\nkontrast",
          "hist_esitleme": "Histogram\neşitleme", "clahe": "CLAHE"}
DET_COLORS = {"Haar": "#4C72B0", "YOLO": "#DD8452"}
VER_COLORS = ["#8C8C8C", "#55A868", "#C44E52", "#8172B2"]


def bars_by_version(ax, summary, metric, fmt="%.2f"):
    """Her sürüm için iki çubuk (Haar ve YOLO) çizer."""
    x = np.arange(len(C.VERSIONS))
    dets = list(summary.detector.unique())
    w = 0.8 / len(dets)
    for k, det in enumerate(dets):
        vals = summary[summary.detector == det].set_index("version").loc[C.VERSIONS, metric]
        bars = ax.bar(x + (k - (len(dets) - 1) / 2) * w, vals, w, label=det, color=DET_COLORS.get(det))
        ax.bar_label(bars, fmt=fmt, fontsize=8, padding=2)
    ax.set_xticks(x, [LABELS[v] for v in C.VERSIONS])
    ax.grid(axis="y", alpha=0.3)


def single(summary, metric, ylabel, fname, ylim=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    bars_by_version(ax, summary, metric)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def precision_recall(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric, title in zip(axes, ["precision", "recall"], ["Precision", "Recall"]):
        bars_by_version(ax, summary, metric)
        ax.set_title(title)
        ax.set_ylim(0, 1.12)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "precision_recall.png", dpi=150)
    plt.close(fig)


def by_condition(bycond):
    dets = list(bycond.detector.unique())
    conds = [c for c in C.CONDITIONS if c in set(bycond.condition)]
    fig, axes = plt.subplots(1, len(dets), figsize=(6 * len(dets), 4), sharey=True, squeeze=False)
    for ax, det in zip(axes[0], dets):
        d = bycond[bycond.detector == det]
        x = np.arange(len(conds))
        w = 0.8 / len(C.VERSIONS)
        for k, ver in enumerate(C.VERSIONS):
            vals = [d[(d.version == ver) & (d.condition == c)].F1.sum() for c in conds]
            ax.bar(x + (k - 1.5) * w, vals, w, label=LABELS[ver].replace("\n", " "), color=VER_COLORS[k])
        ax.set_xticks(x, [C.CONDITIONS[c] for c in conds])
        ax.set_title(det)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("F1")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(C.VERSIONS), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "f1_by_condition.png", dpi=150)
    plt.close(fig)


def fp_fn_haar(summary):
    """Haar'da iyileştirmenin yan etkisi: FN azalırken FP artıyor mu?"""
    s = summary[summary.detector == "Haar"].set_index("version").loc[C.VERSIONS]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(C.VERSIONS))
    b1 = ax.bar(x - 0.2, s.FP, 0.4, label="FP (yanlış kutu)", color="#C44E52")
    b2 = ax.bar(x + 0.2, s.FN, 0.4, label="FN (kaçırılan yüz)", color="#DD8452")
    ax.bar_label(b1, fontsize=8, padding=2)
    ax.bar_label(b2, fontsize=8, padding=2)
    ax.set_xticks(x, [LABELS[v] for v in C.VERSIONS])
    ax.set_ylabel("adet")
    ax.set_title("Haar: yanlış ve kaçırılan yüzler")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fp_fn_haar.png", dpi=150)
    plt.close(fig)


def timing(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in zip(axes, ["mean_infer_ms", "mean_e2e_ms"],
                              ["Ortalama çıkarım süresi (yalnız dedektör)",
                               "Ortalama uçtan uca süre (iyileştirme + dedektör)"]):
        bars_by_version(ax, summary, col, fmt="%.0f")
        ax.set_ylabel("ms / görüntü")
        ax.set_title(title, fontsize=10)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "timing.png", dpi=150)
    plt.close(fig)


def quality_vs_f1(summary, stats):
    """Araştırma sorusu: görsel kalite (kontrast / entropi) arttıkça F1 artıyor mu?"""
    q = stats.groupby("version")[["mean_intensity", "contrast_std", "entropy"]].mean().loc[C.VERSIONS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, xl in zip(axes, ["contrast_std", "entropy"],
                           ["Ortalama kontrast (gri std)", "Ortalama entropi (bit)"]):
        for det in summary.detector.unique():
            s = summary[summary.detector == det].set_index("version").loc[C.VERSIONS]
            ax.plot(q[col], s.F1, "o", color=DET_COLORS.get(det), label=det, markersize=8)
            for v in C.VERSIONS:
                ax.annotate(LABELS[v].replace("\n", " "), (q[col][v], s.F1[v]), fontsize=7,
                            xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel(xl)
        ax.set_ylabel("F1")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Görsel olarak 'daha iyi' görüntü = daha yüksek tespit başarısı mı?", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "quality_vs_f1.png", dpi=150)
    plt.close(fig)
    q.round(2).to_csv(C.RESULTS_DIR / "image_quality_by_version.csv")


def error_map(per_image):
    """Her görüntünün her deneydeki FP / FN sayısı (hata haritası)."""
    from matplotlib.colors import ListedColormap
    order = {c: i for i, c in enumerate(C.CONDITIONS)}
    imgs = sorted(per_image.image.unique(), key=lambda s: (order.get(s.split("_")[0], 99), s))
    dets = list(per_image.detector.unique())
    cols = [(d, v) for d in dets for v in C.VERSIONS]
    err = np.zeros((len(imgs), len(cols)))
    lab = [[""] * len(cols) for _ in imgs]
    for j, (det, ver) in enumerate(cols):
        for i, im in enumerate(imgs):
            r = per_image[(per_image.detector == det) & (per_image.version == ver) & (per_image.image == im)].iloc[0]
            err[i, j] = r.FP + r.FN
            lab[i][j] = f"{int(r.FP)}/{int(r.FN)}" if r.FP + r.FN else "OK"
    cmap = ListedColormap(["#FFFFFF", "#FBE3C8", "#F4B183", "#E07B53", "#C44E52", "#8E2A2E"])
    fig, ax = plt.subplots(figsize=(9, 10.5))
    ax.imshow(np.minimum(err, 5), cmap=cmap, vmin=0, vmax=5, aspect="auto")
    for i in range(len(imgs)):
        for j in range(len(cols)):
            ax.text(j, i, lab[i][j], ha="center", va="center", fontsize=9,
                    color="white" if err[i, j] >= 4 else "#222")
    short = {"ham": "Ham", "parlaklik_kontrast": "Parl./kont.", "hist_esitleme": "Hist. eşit.", "clahe": "CLAHE"}
    ax.set_xticks(range(len(cols)), [f"{d}\n{short[v]}" for d, v in cols], fontsize=9)
    ax.set_yticks(range(len(imgs)), [s.rsplit(".", 1)[0] for s in imgs], fontsize=9)
    ax.xaxis.tick_top()
    ax.axvline(len(C.VERSIONS) - 0.5, color="#333", lw=2)
    ax.set_title("Görüntü bazında hatalar (hücre: FP / FN, OK = hatasız)", fontsize=11, pad=40)
    fig.tight_layout()
    fig.savefig(FIG / "error_map.png", dpi=140)
    plt.close(fig)

def montages(per_image):
    """Her koşuldan ilk görüntü (satır) x 4 sürüm (sütun), kutular çizili."""
    for det in per_image.detector.unique():
        rows = []
        for cond in [c for c in C.CONDITIONS if c in set(per_image.condition)]:
            name = sorted(per_image[per_image.condition == cond].image.unique())[0]
            tiles = []
            for ver in C.VERSIONS:
                img = cv2.imread(str(C.RESULTS_DIR / "vis" / det / ver / name))
                h, w = img.shape[:2]
                tiles.append(cv2.resize(img, (480, round(480 * h / w))))
            hmax = max(t.shape[0] for t in tiles)
            tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
            rows.append(np.hstack(tiles))
        wmax = max(r.shape[1] for r in rows)
        rows = [cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
        cv2.imwrite(str(C.RESULTS_DIR / "vis" / f"montage_{det}.jpg"), np.vstack(rows))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(C.RESULTS_DIR / "summary.csv")
    bycond = pd.read_csv(C.RESULTS_DIR / "summary_by_condition.csv")
    per_image = pd.read_csv(C.RESULTS_DIR / "per_image.csv")
    stats = pd.read_csv(C.RESULTS_DIR / "image_stats.csv")

    single(summary, "F1", "F1", "f1_by_version.png", (0, 1.12))
    single(summary, "MAE", "MAE (yüz / görüntü)", "mae_by_version.png")
    precision_recall(summary)
    by_condition(bycond)
    fp_fn_haar(summary)
    timing(summary)
    quality_vs_f1(summary, stats)
    error_map(per_image)
    montages(per_image)
    print(f"Grafikler: {FIG}")
    print(f"Montajlar: {C.RESULTS_DIR / 'vis'}")


if __name__ == "__main__":
    main()