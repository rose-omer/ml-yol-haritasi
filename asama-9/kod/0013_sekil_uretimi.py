"""Ders 0013: şekil üretimi — matplotlib yayın stili ve excalidraw sahnesi.

Bölümler:
1. Yayın stili yardımcısı: ortam profilleri, tema, palet, rcParams, kaydetme
2. Yazı boyutu, çizgi kalınlığı ve DPI: görünen piksel türetmesinin ölçümle denetimi
3. Renk: renk körlüğü benzetimi, ΔE uzaklığı, gri ton ve kontrast
4. Ablation sonucu: güven aralıklı çubuk grafik (açık ve koyu tema, PNG ve SVG)
5. Gecikme-verim eğrisi (yapay ölçüm)
6. Şekil türleri: GridSpec ile beş panel ve güven aralığı bandı
7. Şekil denetçisi: eksen adı, birim, en küçük yazı, taşma, çakışma
8. Excalidraw sahnesi: mimari şema JSON'u, denetimi ve önizlemesi
Bütün sayılar yapay örnek veridir. Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from scipy import stats

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 13
sys.stdout.reconfigure(encoding="utf-8")          # Windows konsolunda Δ, ≥ gibi karakterler için
sonuclar = []


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    sonuclar.append(bool(kosul))


# ============================================================ 1. yayın stili
# Ortam profili: şeklin basıldığı ya da gösterildiği genişlik ve yazı boyutları.
# hedef_px: şeklin ekranda kaplayacağı CSS piksel genişliği (None: kâğıtta gerçek boy).
ORTAMLAR = {
    "medium": dict(genislik_in=7.0, oran=0.62, dpi=200, yazi_pt=11, kucuk_pt=10, cizgi_pt=1.5, hedef_px=700),
    "makale": dict(genislik_in=3.3, oran=0.75, dpi=300, yazi_pt=8, kucuk_pt=7, cizgi_pt=1.0, hedef_px=None),
    "slayt":  dict(genislik_in=10.0, oran=0.56, dpi=150, yazi_pt=18, kucuk_pt=16, cizgi_pt=2.5, hedef_px=1440),
}
# Tema: zemin, yazı ve ızgara ders.css'ten (açıkta --kagit, koyuda --zemin); gri koda özgüdür.
TEMALAR = {
    "acik": dict(zemin="#ffffff", metin="#1f2328", soluk="#5c6570", izgara="#dcd8cf", gri="#9aa0a6"),
    "koyu": dict(zemin="#14171b", metin="#e3e6ea", soluk="#9aa4af", izgara="#343a42", gri="#6b7280"),
}
# Okabe-Ito paleti: renk körlüğünde ayırt edilebilir sekiz renk.
PALET = {"mavi": "#0072B2", "kizil": "#D55E00", "yesil": "#009E73", "mor": "#CC79A7",
         "turuncu": "#E69F00", "acik_mavi": "#56B4E9", "sari": "#F0E442", "siyah": "#000000"}
SERI = ["mavi", "kizil", "yesil", "mor"]          # seri sırası (dördü de iki temada 3:1 kontrastı geçer)
# Tutarlı renk eşlemesi: aynı yöntem her şekilde aynı renkte.
RENK_ESLEME = {"tam": "mavi", "- veri artırma": "kizil", "- mixup": "yesil", "- EMA": "mor", "temel": "gri"}
VURGU_RENK = "#ffc9c9"           # şemada tek vurgu rengi; veri renklerinden ayrı


def renk(ad, tema="acik"):
    anahtar = RENK_ESLEME.get(ad, ad)
    return TEMALAR[tema]["gri"] if anahtar == "gri" else PALET[anahtar]


def yayin_stili(ortam="medium", tema="acik"):
    """plt.rc_context ile kullanılacak rcParams sözlüğü."""
    o, t = ORTAMLAR[ortam], TEMALAR[tema]
    return {
        "figure.figsize": (o["genislik_in"], o["genislik_in"] * o["oran"]),
        "figure.dpi": 100, "savefig.dpi": o["dpi"],
        "figure.constrained_layout.use": True,
        "font.family": "DejaVu Sans",
        "font.size": o["yazi_pt"], "axes.labelsize": o["yazi_pt"], "axes.titlesize": o["yazi_pt"],
        "xtick.labelsize": o["kucuk_pt"], "ytick.labelsize": o["kucuk_pt"], "legend.fontsize": o["kucuk_pt"],
        "lines.linewidth": o["cizgi_pt"], "axes.linewidth": 0.8, "lines.markersize": 5,
        "axes.prop_cycle": cycler(color=[PALET[k] for k in SERI]),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.linewidth": 0.6, "grid.color": t["izgara"], "axes.axisbelow": True,
        "figure.facecolor": t["zemin"], "axes.facecolor": t["zemin"], "savefig.facecolor": t["zemin"],
        "text.color": t["metin"], "axes.labelcolor": t["metin"], "axes.edgecolor": t["soluk"],
        "xtick.color": t["soluk"], "ytick.color": t["soluk"],
        "xtick.labelcolor": t["metin"], "ytick.labelcolor": t["metin"],
        "legend.frameon": False, "errorbar.capsize": 4,
        "svg.fonttype": "none",            # SVG'de yazı yol (path) değil, düzenlenebilir metin
    }


def virgul_eksen(ax, eksenler="xy"):
    """Eksen sayılarında ondalık virgül ve gerçek eksi işareti."""
    bicim = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    if "x" in eksenler:
        ax.xaxis.set_major_formatter(bicim)
    if "y" in eksenler:
        ax.yaxis.set_major_formatter(bicim)


def kaydet(fig, ad, ortam="medium", svg=False):
    """PNG'yi ortamın DPI'sıyla kaydeder; bbox_inches kullanılmaz, boyut sabit kalır."""
    yol = CIKTI / f"0013_{ad}.png"
    fig.savefig(yol, dpi=ORTAMLAR[ortam]["dpi"])
    yollar = [yol]
    if svg:
        yollar.append(CIKTI / f"0013_{ad}.svg")
        fig.savefig(yollar[-1], format="svg")
    return yollar


def gorunen_px(pt, ortam="medium"):
    """pt boyutlu yazının hedef genişlikte görünen CSS pikseli: pt * W / (72 * w_in)."""
    o = ORTAMLAR[ortam]
    return pt * o["hedef_px"] / (72 * o["genislik_in"])


print("=== 1. Yayın stili yardımcısı ===")
for ad, o in ORTAMLAR.items():
    px = f"{gorunen_px(o['kucuk_pt'], ad):.2f} px" if o["hedef_px"] else "kâğıtta gerçek boy"
    print(f"  {ad:7s}: {o['genislik_in']} in x {o['dpi']} dpi = {round(o['genislik_in'] * o['dpi'])} px; "
          f"yazı {o['yazi_pt']} pt, küçük {o['kucuk_pt']} pt -> {px}")
stil = yayin_stili("medium", "acik")
with plt.rc_context(stil):
    denetle("rc_context içinde font.size = 11", plt.rcParams["font.size"] == 11)
denetle("rc_context dışında font.size eski değerine döndü", plt.rcParams["font.size"] == 10)

# ============================================================ 2. yazı, çizgi, DPI
print("\n=== 2. Yazı boyutu, çizgi kalınlığı ve DPI ===")


def yazi_olc(dpi, pt=10):
    fig = plt.figure(figsize=(7, 4.34), dpi=dpi)
    t = fig.text(0.5, 0.5, "Hg", fontsize=pt)
    fig.canvas.draw()
    h = t.get_window_extent().height
    cizgi = fig.canvas.get_renderer().points_to_pixels(1.5)
    plt.close(fig)
    return h, cizgi


for dpi in (100, 200):
    h, c = yazi_olc(dpi)
    print(f"  dpi={dpi}: 10 pt -> pt*dpi/72 = {10 * dpi / 72:.2f} px (em); 'Hg' kutusu {h:.2f} px; "
          f"1,5 pt çizgi {c:.3f} px; 700 px'e ölçeklenince kutu {h * 700 / (7 * dpi):.2f} px")
h100, c100 = yazi_olc(100)
h200, c200 = yazi_olc(200)
denetle("çizgi: points_to_pixels(1.5) = 1.5*dpi/72 (iki DPI)", np.isclose(c100, 1.5 * 100 / 72) and np.isclose(c200, 1.5 * 200 / 72))
denetle(f"yazı kutusu DPI ile doğrusal büyür: oran {h200 / h100:.4f} ~ 2 (±%2)", abs(h200 / h100 - 2) < 0.04)
fark = abs(h200 * 700 / 1400 - h100 * 700 / 700)
denetle(f"aynı sütuna ölçeklenince görünen boy DPI'dan bağımsız: fark {fark:.3f} px < 0,5", fark < 0.5)
print(f"  makaleye küçültme: 7 in şekil 3,3 in sütuna sığdırılırsa 10 pt -> {10 * 3.3 / 7:.2f} pt")

with plt.rc_context(yayin_stili("medium")):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x (birim)")
    ax.set_ylabel("y (birim)")
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=200)
    tampon.seek(0)
    boy = plt.imread(tampon).shape
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=200, bbox_inches="tight")
    tampon.seek(0)
    boy_siki = plt.imread(tampon).shape
    plt.close(fig)
print(f"  PNG boyu (yükseklik, genişlik): sabit {boy[:2]}; bbox_inches='tight' ile {boy_siki[:2]}")
denetle("PNG = 7 in x 200 dpi = 1400 px genişlik, 868 px yükseklik", boy[:2] == (868, 1400))
denetle("bbox_inches='tight' piksel boyunu değiştirir", boy_siki[:2] != (868, 1400))

# ============================================================ 3. renk
print("\n=== 3. Renk: renk körlüğü benzetimi, ΔE, gri ton, kontrast ===")
# Machado, Oliveira, Fernandes (2009) tam şiddet benzetim matrisleri (doğrusal RGB'de uygulanır).
CVD = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}
RGB2XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
BEYAZ = RGB2XYZ.sum(axis=1)                       # D65 beyazı: RGB = (1, 1, 1)


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def dogrusal(c):
    """sRGB (gama kodlu) -> doğrusal ışık."""
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gama(c):
    """doğrusal -> sRGB (gösterim için)."""
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lab(lin):
    t = RGB2XYZ @ lin / BEYAZ
    d = 6 / 29
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def delta_e(a, b):
    return float(np.linalg.norm(lab(a) - lab(b)))


def benzet(lin, kip):
    return lin if kip == "normal" else np.clip(CVD[kip] @ lin, 0, 1)


def parlaklik(h):
    return float(np.array([0.2126, 0.7152, 0.0722]) @ dogrusal(hex_rgb(h)))


def kontrast(h1, h2):
    l1, l2 = sorted([parlaklik(h1), parlaklik(h2)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


# Elle örnek: #0072B2
c = hex_rgb("#0072B2")
cl = dogrusal(c)
print(f"  #0072B2: sRGB {np.round(c, 4)} -> doğrusal {np.round(cl, 5)}; Y = {parlaklik('#0072B2'):.5f}; "
      f"beyaza kontrast {kontrast('#0072B2', '#ffffff'):.3f}")
OKABE4 = [PALET[k] for k in SERI]                # şekillerde kullanılan seri dörtlüsü
TAB4 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]       # matplotlib varsayılanı (tab10) ilk dört
ESIK_DE = 10.0
en_kucuk = {}
for ad, p in [("Okabe-Ito", OKABE4), ("tab10", TAB4)]:
    satir = []
    for kip in ["normal", "protan", "deutan", "tritan"]:
        renkler = [benzet(dogrusal(hex_rgb(h)), kip) for h in p]
        m = min(delta_e(a, b) for a, b in combinations(renkler, 2))
        en_kucuk[(ad, kip)] = m
        satir.append(f"{kip} {m:5.1f}")
    print(f"  {ad:9s} en küçük çift ΔE76: " + " | ".join(satir))
denetle(f"Okabe-Ito (4 renk): her kipte en küçük ΔE >= {ESIK_DE:g}", min(v for (a, _), v in en_kucuk.items() if a == "Okabe-Ito") >= ESIK_DE)
denetle(f"tab10 (4 renk): protan kipinde en küçük ΔE < {ESIK_DE:g} (turuncu-yeşil karışır)", en_kucuk[("tab10", "protan")] < ESIK_DE)
gri_ton = sorted(parlaklik(h) for h in OKABE4)
print(f"  Okabe-Ito dört rengin parlaklığı (Y): {[round(v, 3) for v in gri_ton]}")
print("  Kontrast (renk : açık zemin / koyu zemin), eşik 3:")
gecen = []
for k in ["mavi", "kizil", "yesil", "mor", "turuncu", "acik_mavi"]:
    ka, kk = kontrast(PALET[k], TEMALAR["acik"]["zemin"]), kontrast(PALET[k], TEMALAR["koyu"]["zemin"])
    print(f"    {k:9s} {PALET[k]}: {ka:5.2f} / {kk:5.2f}")
    if ka >= 3 and kk >= 3:
        gecen.append(k)
print(f"  iki temada da >= 3: {gecen}")
denetle("seri renklerinin dördü (mavi, kızıl, yeşil, mor) iki temada da kontrast >= 3", all(k in gecen for k in SERI))
denetle("turuncu açık zeminde kontrast < 3 (çizgi rengi olarak seçilmez)", "turuncu" not in gecen)

# Palet şekli: satırlar görme kipi, sütunlar renk
with plt.rc_context(yayin_stili("medium")):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    kipler = ["normal", "protan", "deutan", "tritan", "gri"]
    for i, kip in enumerate(kipler):
        for j, h in enumerate(OKABE4 + TAB4):
            lin = dogrusal(hex_rgb(h))
            if kip == "gri":
                y = float(np.array([0.2126, 0.7152, 0.0722]) @ lin)
                g = gama(np.array([y, y, y]))
            else:
                g = gama(benzet(lin, kip))
            ax.add_patch(plt.Rectangle((j + (0.4 if j >= 4 else 0), -i), 0.9, 0.85, color=g))
    ax.set_xlim(-0.1, 8.4)
    ax.set_ylim(-4.2, 0.95)
    ax.set_yticks([-i + 0.42 for i in range(5)], ["normal", "protanopi", "döteranopi", "tritanopi", "gri ton"])
    ax.set_xticks([1.95, 6.35], ["Okabe-Ito (seri dörtlüsü)", "tab10 (ilk dört)"])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    kaydet(fig, "palet")
    plt.close(fig)

# ============================================================ 4. ablation
print("\n=== 4. Ablation: güven aralıklı çubuk grafik ===")
# Yapay örnek: 5 eşli tohum; "tam" satırı Ders 0008'deki A yöntemiyle aynı sayılar.
ABLATION = {
    "tam":            [91.2, 90.8, 91.6, 90.9, 91.5],
    "- veri artırma": [89.4, 89.0, 89.9, 89.1, 89.6],
    "- mixup":        [90.9, 90.2, 91.3, 90.5, 91.1],
    "- EMA":          [91.3, 90.5, 91.6, 90.7, 91.6],
    "temel":          [87.9, 87.5, 88.6, 87.7, 88.3],
}


def t_araligi(x, guven=0.95):
    x = np.asarray(x, dtype=float)
    n = x.size
    s = x.std(ddof=1)
    tk = stats.t.ppf(0.5 + guven / 2, df=n - 1)
    return x.mean(), s, tk, tk * s / np.sqrt(n)


ort, s, tk, yg = t_araligi(ABLATION["tam"])
print(f"  tam: ortalama {ort:.3f}, s {s:.4f}, t* {tk:.4f}, yarı genişlik {yg:.4f}")
kosullar = [k for k in ABLATION if k != "tam"]
farklar = {k: np.round(np.array(ABLATION[k]) - np.array(ABLATION["tam"]), 10) for k in kosullar}
ozet = {}
for k in kosullar:
    m, sd, _, h = t_araligi(farklar[k])
    ozet[k] = (m, m - h, m + h)
    print(f"  {k:15s} d = {farklar[k]} -> ort {m:+.3f}, s_d {sd:.4f}, %95 GA [{m - h:+.3f}, {m + h:+.3f}]"
          f"{'  (sıfırı içerir)' if m - h < 0 < m + h else ''}")
VURGU = "- veri artırma"


def ablation_ciz(tema):
    T = TEMALAR[tema]
    with plt.rc_context(yayin_stili("medium", tema)):
        fig, ax = plt.subplots()
        x = np.arange(len(kosullar))
        m = np.array([ozet[k][0] for k in kosullar])
        alt = np.array([ozet[k][1] for k in kosullar])
        ust = np.array([ozet[k][2] for k in kosullar])
        ax.bar(x, m, width=0.6, color=[renk(k, tema) if k == VURGU else T["gri"] for k in kosullar], zorder=2)
        kap = ax.errorbar(x, m, yerr=[m - alt, ust - m], fmt="none", ecolor=T["metin"], elinewidth=1.2, zorder=3)
        kaydirma = np.linspace(-0.12, 0.12, 5)
        for i, k in enumerate(kosullar):
            ax.scatter(x[i] + kaydirma, farklar[k], s=14, color=T["metin"], alpha=0.75, zorder=4, linewidths=0)
        ax.axhline(0, color=T["metin"], linewidth=0.8)
        ax.set_xticks(x, [k.replace("- ", "− ") for k in kosullar])     # etikette gerçek eksi işareti
        ax.set_ylabel("Test doğruluğu farkı (yüzde puanı)")
        ax.set_xlabel("Ablation koşulu")
        virgul_eksen(ax, "y")
        yollar = kaydet(fig, f"ablation_{tema}", svg=(tema == "acik"))
    return fig, kap, yollar


for tema in ("acik", "koyu"):
    fig, kap, yollar = ablation_ciz(tema)
    if tema == "acik":
        bolumler = kap.lines[2][0].get_segments()
        okunan = [(sg[0][1], sg[1][1]) for sg in bolumler]
        beklenen = [(ozet[k][1], ozet[k][2]) for k in kosullar]
        denetle("hata çubuğu uçları t aralığıyla aynı (şekilden geri okundu)", np.allclose(okunan, beklenen))
        fig_ablation = fig
    else:
        plt.close(fig)
    boy = plt.imread(yollar[0]).shape
    print(f"  {yollar[0].name}: {boy[1]} x {boy[0]} px, {yollar[0].stat().st_size / 1024:.1f} KB")
    denetle(f"{tema}: PNG genişliği 1400 px", boy[1] == 1400)
svg_metin = (CIKTI / "0013_ablation_acik.svg").read_text(encoding="utf-8")
tampon = io.StringIO()
with plt.rc_context({"svg.fonttype": "path"}):
    fig_ablation.savefig(tampon, format="svg")
svg_yol = tampon.getvalue()
print(f"  SVG fonttype='none': {len(svg_metin) / 1024:.1f} KB, <text> sayısı {svg_metin.count('<text')}; "
      f"fonttype='path': {len(svg_yol) / 1024:.1f} KB, <text> sayısı {svg_yol.count('<text')}")
denetle("SVG'de yazı düzenlenebilir metin olarak duruyor (fonttype='none')", svg_metin.count("<text") > 0 and "doğruluğu" in svg_metin)
denetle("fonttype='path' ile SVG'de <text> yok (yazı yola çevrildi)", svg_yol.count("<text") == 0)

# ============================================================ 5. gecikme-verim
print("\n=== 5. Gecikme-verim eğrisi (yapay ölçüm) ===")
rng = np.random.default_rng(TOHUM)
A_MS, B_MS, SIGMA, SLO = 2.0, 0.5, 0.08, 15.0          # t(B) = a + b*B; çarpımsal log-normal gürültü
BATCH = np.array([1, 2, 4, 8, 16, 32, 64])
ornekler = {B: (A_MS + B_MS * B) * np.exp(SIGMA * rng.standard_normal(300)) for B in BATCH}
medyan = np.array([np.median(ornekler[B]) for B in BATCH])
p5 = np.array([np.percentile(ornekler[B], 5) for B in BATCH])
p95 = np.array([np.percentile(ornekler[B], 95) for B in BATCH])
verim = BATCH / medyan * 1000                           # örnek/s
for B, md, a5, a95, v in zip(BATCH, medyan, p5, p95, verim):
    print(f"  B={B:2d}: medyan {md:6.2f} ms, p5 {a5:6.2f}, p95 {a95:6.2f} ms, verim {v:7.1f} örnek/s")
X = np.column_stack([np.ones_like(BATCH, dtype=float), BATCH])
a_hat, b_hat = np.linalg.lstsq(X, medyan, rcond=None)[0]
print(f"  en küçük kareler: a = {a_hat:.3f} ms (gerçek {A_MS}), b = {b_hat:.4f} ms (gerçek {B_MS})")
print(f"  doyma verimi 1/b = {1000 / B_MS:.0f} örnek/s; yarı doyma B = a/b = {A_MS / B_MS:g}")
B_analitik = (SLO / np.exp(1.645 * SIGMA) - A_MS) / B_MS
B_secilen = BATCH[p95 <= SLO].max()
print(f"  SLO p95 <= {SLO:g} ms: analitik B <= {B_analitik:.2f}; ızgarada seçilen B = {B_secilen}, "
      f"verim {verim[BATCH == B_secilen][0]:.1f} örnek/s")
denetle("a ve b tahmini gerçeğe yakın (|Δa| < 0,1 ms, |Δb| < 0,01 ms)", abs(a_hat - A_MS) < 0.1 and abs(b_hat - B_MS) < 0.01)
denetle("ölçülen seçim, analitik sınırın altındaki en büyük ızgara değeri", B_secilen == BATCH[BATCH <= B_analitik].max())
denetle("verim B ile artar ve 1/b'nin altında kalır", np.all(np.diff(verim) > 0) and verim.max() < 1000 / B_MS)

with plt.rc_context(yayin_stili("medium")):
    T = TEMALAR["acik"]
    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.fill_between(BATCH, p5, p95, color=PALET["mavi"], alpha=0.2, linewidth=0, label="p5-p95 yayılımı")
    ax1.plot(BATCH, medyan, "o-", color=PALET["mavi"], label="medyan")
    ax1.axhline(SLO, color=T["metin"], linestyle="--", linewidth=1)
    ax1.text(1, SLO + 0.6, "SLO p95 = 15 ms", fontsize=10)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(BATCH, [str(b) for b in BATCH])
    ax1.minorticks_off()
    ax1.set_xlabel("Batch boyutu B (örnek)")
    ax1.set_ylabel("Gecikme (ms)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
    secim = BATCH == B_secilen
    ax2.plot(p95, verim, "o-", color=T["gri"])
    ax2.plot(p95[secim], verim[secim], "o", color=PALET["kizil"], markersize=9, zorder=3)
    ax2.axvline(SLO, color=T["metin"], linestyle="--", linewidth=1)
    for B, xv, yv in zip(BATCH, p95, verim):
        ax2.annotate(f"B={B}", (xv, yv), xytext=(4, -12), textcoords="offset points", fontsize=10)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"])
    ax2.minorticks_off()
    ax2.set_xlabel("p95 gecikme (ms)")
    ax2.set_ylabel("Verim (örnek/s)")
    virgul_eksen(ax1, "y")
    fig_gecikme = fig
    kaydet(fig, "gecikme_verim")

# ============================================================ 6. şekil türleri
print("\n=== 6. Şekil türleri: GridSpec ile beş panel ===")
rng = np.random.default_rng(TOHUM + 1)
epoch = np.arange(1, 31)
egriler = np.array([90 - 30 * np.exp(-epoch / 6) + rng.normal(0, 0.8, epoch.size) for _ in range(5)])
e_ort = egriler.mean(axis=0)
e_yg = stats.t.ppf(0.975, 4) * egriler.std(axis=0, ddof=1) / np.sqrt(5)
print(f"  öğrenme eğrisi: epoch 30'da ortalama {e_ort[-1]:.2f}, %95 GA yarı genişlik {e_yg[-1]:.2f}; "
      f"bant ortalama yarı genişliği {e_yg.mean():.2f}")
param = rng.uniform(5, 90, 20)
dogruluk = 84 + 3 * np.log(param) + rng.normal(0, 0.8, 20)
r = np.corrcoef(np.log(param), dogruluk)[0, 1]
print(f"  ilişki paneli: ln(parametre) ile doğruluk korelasyonu r = {r:.3f}")
with plt.rc_context(yayin_stili("medium")):
    T = TEMALAR["acik"]
    fig = plt.figure(figsize=(7, 5.4))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.1])
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])
    axd = fig.add_subplot(gs[1, :2])
    axe = fig.add_subplot(gs[1, 2])
    m = [ozet[k][0] for k in kosullar]
    axa.bar(range(4), m, color=[renk(k) if k == VURGU else T["gri"] for k in kosullar])
    axa.set_xticks(range(4), ["− artırma", "− mixup", "− EMA", "temel"], rotation=90)
    axa.set_xlabel("Koşul")
    axa.set_ylabel("Fark (puan)")
    axa.set_title("(a) Karşılaştırma")
    axb.hist(ornekler[8], bins=20, color=PALET["mavi"], alpha=0.85)
    axb.set_xlabel("Gecikme (ms)")
    axb.set_ylabel("Sayı (adet)")
    axb.set_title("(b) Dağılım")
    axc.scatter(param, dogruluk, s=14, color=PALET["mavi"])
    axc.set_xlabel("Parametre (milyon)")
    axc.set_ylabel("Doğruluk (%)")
    axc.set_title("(c) İlişki")
    for e in egriler:
        axd.plot(epoch, e, color=T["gri"], linewidth=0.6)
    axd.fill_between(epoch, e_ort - e_yg, e_ort + e_yg, color=PALET["mavi"], alpha=0.25, linewidth=0, label="%95 GA (n = 5)")
    axd.plot(epoch, e_ort, color=PALET["mavi"], label="ortalama")
    axd.set_xlabel("Epoch (adet)")
    axd.set_ylabel("Doğruluk (%)")
    axd.set_title("(d) Eğilim")
    axd.legend(loc="lower right")
    axe.set_axis_off()
    axe.set_xlim(0, 1)
    axe.set_ylim(0, 1)
    for yazi, y in [("Girdi", 0.85), ("Model", 0.5), ("Çıktı", 0.15)]:
        axe.add_patch(FancyBboxPatch((0.2, y - 0.09), 0.6, 0.18, boxstyle="round,pad=0.01",
                                     facecolor=VURGU_RENK if yazi == "Model" else T["zemin"],
                                     edgecolor=T["metin"]))
        axe.text(0.5, y, yazi, ha="center", va="center", fontsize=10)
    for y0, y1 in [(0.76, 0.59), (0.41, 0.24)]:
        axe.add_patch(FancyArrowPatch((0.5, y0), (0.5, y1), arrowstyle="-|>", mutation_scale=12, color=T["metin"]))
    axe.set_title("(e) Mimari")
    virgul_eksen(axa, "y")                     # (a) kategorik: x biçimleyicisi etiketleri ezerdi
    for ax in (axb, axc, axd):
        virgul_eksen(ax)
    fig_turler = fig
    kaydet(fig, "sekil_turleri")

# ============================================================ 7. şekil denetçisi
print("\n=== 7. Şekil denetçisi ===")
EN_KUCUK_PX = 12.0


def gorunur_yazilar(fig):
    fig.canvas.draw()
    yazilar = list(fig.texts)
    for ax in fig.axes:
        yazilar += [ax.title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        if ax.get_legend():
            yazilar += list(ax.get_legend().get_texts())
        for eksen, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lo, hi), max(lo, hi)
            yazilar += [tk.label1 for tk in eksen.get_major_ticks() if lo <= tk.get_loc() <= hi]
    return [t for t in yazilar if t.get_visible() and t.get_text().strip()]


def sayi_mi(yazi):
    try:
        float(yazi.replace(",", ".").replace("−", "-"))
        return True
    except ValueError:
        return False


def sekil_denetle(fig, ortam="medium"):
    sorunlar = []
    fig.canvas.draw()
    for i, ax in enumerate(fig.axes):
        if not ax.axison:
            continue
        for ad, eksen in (("x", ax.xaxis), ("y", ax.yaxis)):
            etiket = eksen.get_label_text()
            lo, hi = sorted(eksen.get_view_interval())
            isaretler = [tk.label1.get_text() for tk in eksen.get_major_ticks() if lo <= tk.get_loc() <= hi]
            kategorik = not all(sayi_mi(y) for y in isaretler if y)      # işaret etiketi sayı değilse
            if not etiket.strip():
                sorunlar.append(f"eksen {i}: {ad} adı yok")
            elif not kategorik and "(" not in etiket:
                sorunlar.append(f"eksen {i}: {ad} adında birim yok: '{etiket}'")
    yazilar = gorunur_yazilar(fig)
    r = fig.canvas.get_renderer()
    kutu = fig.bbox
    hedef = ORTAMLAR[ortam]["hedef_px"]
    for t in yazilar:
        px = t.get_fontsize() * hedef / (72 * fig.get_figwidth())      # şekil hedef_px genişliğe ölçeklenir
        if px < EN_KUCUK_PX:
            sorunlar.append(f"küçük yazı {px:.1f} px: '{t.get_text()[:20]}'")
        b = t.get_window_extent(r)
        if b.x0 < kutu.x0 - 1 or b.x1 > kutu.x1 + 1 or b.y0 < kutu.y0 - 1 or b.y1 > kutu.y1 + 1:
            sorunlar.append(f"şekil dışına taşan yazı: '{t.get_text()[:20]}'")
    for ax in fig.axes:
        for eksen in (ax.xaxis, ax.yaxis):
            etiketler = [t for t in yazilar if t in [tk.label1 for tk in eksen.get_major_ticks()]]
            for t1, t2 in combinations(etiketler, 2):
                if t1.get_window_extent(r).overlaps(t2.get_window_extent(r)):
                    sorunlar.append(f"çakışan işaret etiketi: '{t1.get_text()}' / '{t2.get_text()}'")
                    break
    return sorunlar


for ad, f in [("ablation_acik", fig_ablation), ("gecikme_verim", fig_gecikme), ("sekil_turleri", fig_turler)]:
    s = sekil_denetle(f)
    print(f"  {ad}: {len(gorunur_yazilar(f))} yazı denetlendi, sorun {len(s)}")
    for x in s:
        print(f"    - {x}")
    denetle(f"{ad}: denetçi sorun bulmadı", len(s) == 0)
    plt.close(f)
with plt.rc_context(yayin_stili("medium")):
    fig, (ax, ax2) = plt.subplots(1, 2)
    ax.plot(range(12), np.arange(12) ** 1.5)
    ax.set_xticks(range(12), [f"koşul_{i}_uzun_ad" for i in range(12)])
    ax.set_xlabel("Koşul")                      # kategorik eksen: birim gerekmez
    ax.set_ylabel("Gecikme")                    # sayısal eksen: birim eksik
    ax.text(5, 30, "dipnot", fontsize=6)
    ax2.plot([1, 2, 3], [3, 1, 2])
    ax2.set_ylabel("Süre (ms)")                 # x adı hiç yok
    fig.text(0.93, 0.5, "taşan uzun açıklama metni")
    kotu = sekil_denetle(fig)
    plt.close(fig)
print(f"  bilerek bozulmuş şekil: {len(kotu)} sorun")
for s in kotu[:6]:
    print(f"    - {s}")
turler = {"adı yok": any("adı yok" in s for s in kotu), "birim yok": any("birim yok" in s for s in kotu),
          "küçük yazı": any("küçük yazı" in s for s in kotu), "taşan": any("taşan" in s for s in kotu),
          "çakışan": any("çakışan" in s for s in kotu)}
denetle(f"bozuk şekilde beş sorun türünün hepsi yakalandı: {turler}", all(turler.values()))

# ============================================================ 8. excalidraw
print("\n=== 8. Excalidraw sahnesi ===")
IZGARA = 20
CIZGI_RENK = "#1e1e1e"
_sayac = iter(range(1, 10_000))


def _taban(tip, x, y, w, h, **ek):
    n = next(_sayac)
    e = dict(id=f"e{n:03d}", type=tip, x=x, y=y, width=w, height=h, angle=0, strokeColor=CIZGI_RENK,
             backgroundColor="transparent", fillStyle="solid", strokeWidth=2, strokeStyle="solid",
             roughness=1, opacity=100, groupIds=[], frameId=None, roundness=None, seed=1000 + n,
             version=1, versionNonce=2000 + n, isDeleted=False, boundElements=[], updated=1,
             link=None, locked=False)
    e.update(ek)
    return e


def kutu(x, y, w, h, yazi, vurgu=False, boyut=20):
    r = _taban("rectangle", x, y, w, h, roundness={"type": 3},
               backgroundColor=VURGU_RENK if vurgu else "transparent")
    satirlar = yazi.split("\n")
    th = boyut * 1.25 * len(satirlar)
    tw = 0.6 * boyut * max(len(s) for s in satirlar)       # kaba genişlik tahmini
    t = _taban("text", x + (w - tw) / 2, y + (h - th) / 2, tw, th, text=yazi, originalText=yazi,
               fontSize=boyut, fontFamily=1, textAlign="center", verticalAlign="middle",
               containerId=r["id"], autoResize=True, lineHeight=1.25)
    r["boundElements"].append({"type": "text", "id": t["id"]})
    return r, t


def ok(r1, r2, aralik=8):
    x0, y0 = r1["x"] + r1["width"] + aralik, r1["y"] + r1["height"] / 2
    x1 = r2["x"] - aralik
    a = _taban("arrow", x0, y0, x1 - x0, 0, roundness={"type": 2}, points=[[0, 0], [x1 - x0, 0]],
               lastCommittedPoint=None, startArrowhead=None, endArrowhead="arrow", elbowed=False,
               startBinding={"elementId": r1["id"], "focus": 0, "gap": aralik},
               endBinding={"elementId": r2["id"], "focus": 0, "gap": aralik})
    r1["boundElements"].append({"type": "arrow", "id": a["id"]})
    r2["boundElements"].append({"type": "arrow", "id": a["id"]})
    return a


adimlar = ["Kamera\n(RTSP)", "Kod çözme", "Dedektör", "İzleyici", "Olay kaydı"]
kutular, ogeler = [], []
for i, ad in enumerate(adimlar):
    r, t = kutu(40 + i * 220, 120, 160, 80, ad, vurgu=(ad == "Dedektör"))
    kutular.append(r)
    ogeler += [r, t]
for r1, r2 in zip(kutular, kutular[1:]):
    ogeler.append(ok(r1, r2))
baslik = _taban("text", 40, 40, 560, 25, text="Video analitiği hattı: darboğaz dedektörde",
                originalText="Video analitiği hattı: darboğaz dedektörde", fontSize=20, fontFamily=1,
                textAlign="left", verticalAlign="top", containerId=None, autoResize=True, lineHeight=1.25)
ogeler.append(baslik)
sahne = {"type": "excalidraw", "version": 2, "source": "ders-0013",
         "elements": ogeler, "appState": {"viewBackgroundColor": "#ffffff", "gridSize": IZGARA}, "files": {}}
yol = CIKTI / "0013_mimari.excalidraw"
yol.write_text(json.dumps(sahne, ensure_ascii=False, indent=1), encoding="utf-8")
geri = json.loads(yol.read_text(encoding="utf-8"))
E = {e["id"]: e for e in geri["elements"]}
print(f"  {yol.name}: {len(geri['elements'])} öğe ({sum(e['type'] == 'rectangle' for e in E.values())} kutu, "
      f"{sum(e['type'] == 'arrow' for e in E.values())} ok, {sum(e['type'] == 'text' for e in E.values())} yazı), "
      f"{yol.stat().st_size / 1024:.1f} KB")
denetle("kimlikler tekil", len(E) == len(geri["elements"]))
bag_ok = True
for e in E.values():
    for b in e["boundElements"]:
        hedef = E.get(b["id"])
        if hedef is None:
            bag_ok = False
        elif b["type"] == "text":
            bag_ok &= hedef.get("containerId") == e["id"]
        else:
            bag_ok &= e["id"] in (hedef["startBinding"]["elementId"], hedef["endBinding"]["elementId"])
denetle("bağlar iki yönlü tutarlı (kutu <-> yazı, kutu <-> ok)", bag_ok)
uc_ok = True
for a in (e for e in E.values() if e["type"] == "arrow"):
    s, t = E[a["startBinding"]["elementId"]], E[a["endBinding"]["elementId"]]
    bas = (a["x"], a["y"])
    son = (a["x"] + a["points"][-1][0], a["y"] + a["points"][-1][1])
    uc_ok &= bas == (s["x"] + s["width"] + a["startBinding"]["gap"], s["y"] + s["height"] / 2)
    uc_ok &= son == (t["x"] - a["endBinding"]["gap"], t["y"] + t["height"] / 2)
denetle("ok uçları kutu kenarına gap kadar uzakta ve kutu ortasında", uc_ok)
R = [e for e in E.values() if e["type"] == "rectangle"]
denetle(f"kutu konum ve boyutları ızgaranın ({IZGARA}) katı", all(v % IZGARA == 0 for e in R for v in (e["x"], e["y"], e["width"], e["height"])))
denetle("kutular aynı boyda, aynı satırda, eşit aralıklı",
        len({(e["width"], e["height"], e["y"]) for e in R}) == 1 and len(set(np.diff(sorted(e["x"] for e in R)))) == 1)
dolgular = {e["backgroundColor"] for e in E.values()} - {"transparent"}
denetle(f"tek vurgu rengi: {sorted(dolgular)}", len(dolgular) == 1)
sigar = all(E[e["containerId"]]["width"] - 2 * 10 >= e["width"] for e in E.values() if e["type"] == "text" and e["containerId"])
denetle("kutu yazıları kutuya sığıyor (tahmini genişlik + 2 x 10 px pay)", sigar)

with plt.rc_context(yayin_stili("medium") | {"path.sketch": (1.2, 60, 2)}):
    fig, ax = plt.subplots(figsize=(7, 2.0))
    ax.set_axis_off()
    for e in E.values():
        if e["type"] == "rectangle":
            ax.add_patch(FancyBboxPatch((e["x"], -e["y"] - e["height"]), e["width"], e["height"],
                                        boxstyle="round,pad=0,rounding_size=12", linewidth=1.6,
                                        facecolor=e["backgroundColor"] if e["backgroundColor"] != "transparent" else "white",
                                        edgecolor=e["strokeColor"]))
        elif e["type"] == "arrow":
            ax.add_patch(FancyArrowPatch((e["x"], -e["y"]), (e["x"] + e["points"][-1][0], -e["y"]),
                                         arrowstyle="-|>", mutation_scale=14, linewidth=1.6, color=CIZGI_RENK))
        elif e["type"] == "text" and e["containerId"]:
            c = E[e["containerId"]]
            ax.text(c["x"] + c["width"] / 2, -c["y"] - c["height"] / 2, e["text"], ha="center", va="center", fontsize=10)
        else:
            ax.text(e["x"], -e["y"] - 10, e["text"], ha="left", va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(20, 1100)
    ax.set_ylim(-215, -25)
    ax.set_aspect("equal")
    kaydet(fig, "mimari_onizleme")
    plt.close(fig)

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
