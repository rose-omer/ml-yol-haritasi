"""Ders 0003: konferans takvimi ve hakem tutarlılığı hesapları.

Bölümler:
1. Kabul oranı (CVPR 2025, CVPR 2026 resmî sayıları)
2. Takvim: gün farkları ve saat dilimi çevirisi (AoE, HST, UTC -> TSİ)
3. Hakem puanı özeti (NeurIPS 1-6 ölçeği, güven ağırlıklı ortalama)
4. Oyuncak örnek: 8 makale, iki kurul, her kurul 2 makale kabul eder
5. Rastgele karar tabanı: 2p(1-p)
6. Gürültü modeli: analitik tutarsızlık, Monte Carlo denetimi, NeurIPS 2021'e ayar
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


sonuclar = []

# ---------------------------------------------------------------- 1
print("=== 1. Kabul oranı ===")
resmi = {"CVPR 2025": (13008, 2872), "CVPR 2026": (16092, 4089)}
for ad, (basvuru, kabul) in resmi.items():
    print(f"{ad}: {kabul} / {basvuru} = {kabul / basvuru:.4f}")
oran25 = 2872 / 13008
sonuclar.append(denetle("CVPR 2025 oranı 0.22 ± 0.005 (resmî metin: %22)", abs(oran25 - 0.22) < 0.005))
artis = 16092 / 13008 - 1
print(f"Başvuru artışı 2025 -> 2026: {artis:.4f}")
sonuclar.append(denetle("artış 0.24 ± 0.005 (resmî metin: %24)", abs(artis - 0.24) < 0.005))

# ---------------------------------------------------------------- 2
print("\n=== 2. Takvim: gün farkları ===")
# (ad, son tarih, karar, konferans ana oturum başlangıcı) — resmî Dates sayfaları
takvim = [
    ("ICCV 2025", "2025-03-07", "2025-06-25", "2025-10-21"),
    ("CVPR 2026", "2025-11-13", "2026-02-20", "2026-06-05"),
    ("ICLR 2026", "2025-09-24", "2026-01-25", "2026-04-23"),
    ("ICML 2026", "2026-01-28", "2026-04-30", "2026-07-07"),
    ("ECCV 2026", "2026-03-05", "2026-06-17", "2026-09-10"),
    ("NeurIPS 2026", "2026-05-06", "2026-09-24", "2026-12-08"),
    ("CVPR 2027", "2026-11-16", "2027-02-25", "2027-06-22"),
]
g = lambda s: datetime.strptime(s, "%Y-%m-%d")
print(f"{'konferans':<13}{'son tarih':>12}{'->karar':>9}{'->konferans':>13}")
gunler = {}
for ad, son, karar, konf in takvim:
    a, b = (g(karar) - g(son)).days, (g(konf) - g(son)).days
    gunler[ad] = (a, b)
    print(f"{ad:<13}{son:>12}{a:>9}{b:>13}")
sonuclar.append(denetle("CVPR 2027: son tarih -> karar 101 gün (elle hesap)", gunler["CVPR 2027"][0] == 101))
sonuclar.append(denetle("CVPR 2027: son tarih -> konferans 218 gün (elle hesap)", gunler["CVPR 2027"][1] == 218))
yorum = (g("2027-01-25") - g("2026-11-16")).days
print(f"CVPR 2027: son tarih -> hakem yorumları: {yorum} gün")
sonuclar.append(denetle("CVPR 2027: son tarih -> yorumlar 70 gün (elle hesap)", yorum == 70))
ara = (g("2026-03-05") - g("2026-02-20")).days
print(f"CVPR 2026 kararı -> ECCV 2026 son tarihi: {ara} gün")
sonuclar.append(denetle("CVPR 2026 kararından ECCV 2026 son tarihine 13 gün (elle hesap)", ara == 13))

print("\n=== 2b. Saat dilimi: son anın Türkiye saati (TSİ = UTC+3) ===")
TSI = timezone(timedelta(hours=3))
dilimler = [
    ("CVPR 2027 (AoE = UTC-12)", datetime(2026, 11, 16, 23, 59, tzinfo=timezone(timedelta(hours=-12)))),
    ("ICCV 2025 (HST = UTC-10)", datetime(2025, 3, 7, 23, 59, tzinfo=timezone(timedelta(hours=-10)))),
    ("ECCV 2026 (UTC)", datetime(2026, 3, 5, 22, 0, tzinfo=timezone.utc)),
]
for ad, an in dilimler:
    print(f"{ad:<26} {an.isoformat()} -> TSİ {an.astimezone(TSI).strftime('%Y-%m-%d %H:%M')}")
cvpr_tsi = dilimler[0][1].astimezone(TSI)
sonuclar.append(denetle("CVPR 2027 son anı TSİ 2026-11-17 14:59", cvpr_tsi.strftime("%Y-%m-%d %H:%M") == "2026-11-17 14:59"))

# ---------------------------------------------------------------- 3
print("\n=== 3. Hakem puanı özeti (NeurIPS 2025 ölçeği: 1-6, güven 1-5) ===")
puan = np.array([5, 4, 3])
guven = np.array([4, 3, 2])
ort = puan.mean()
agirlikli = (puan * guven).sum() / guven.sum()
print(f"puanlar {puan.tolist()}, güvenler {guven.tolist()}")
print(f"düz ortalama = {ort:.4f}, güven ağırlıklı = {agirlikli:.4f}, yayılım (max-min) = {puan.max() - puan.min()}")
sonuclar.append(denetle("güven ağırlıklı ortalama 38/9", abs(agirlikli - 38 / 9) < 1e-12))

# ---------------------------------------------------------------- 4
print("\n=== 4. Oyuncak örnek: 8 makale, iki kurul, k = 2 kabul ===")
adlar = list("ABCDEFGH")
q = np.array([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5])     # gerçek kalite
e1 = np.array([-1.2, 0.3, 0.6, -0.2, 1.1, 0.0, 0.4, -0.3])    # kurul 1 gürültüsü
e2 = np.array([0.1, -0.1, -0.4, 0.6, 0.2, 1.3, -0.2, 0.5])    # kurul 2 gürültüsü
s1, s2 = q + e1, q + e2
k = 2
kabul1 = {adlar[i] for i in np.argsort(-s1)[:k]}
kabul2 = {adlar[i] for i in np.argsort(-s2)[:k]}
gercek = {adlar[i] for i in np.argsort(-q)[:k]}
print("s1 =", np.round(s1, 2).tolist())
print("s2 =", np.round(s2, 2).tolist())
print(f"kurul 1 kabul: {sorted(kabul1)}, kurul 2 kabul: {sorted(kabul2)}, gerçek en iyi: {sorted(gercek)}")
tutarsiz = kabul1 ^ kabul2
print(f"tutarsız makaleler: {sorted(tutarsiz)} -> oran {len(tutarsiz) / 8:.4f}")
print(f"kurul 1'in kabul edip kurul 2'nin reddettiği pay: {len(kabul1 - kabul2) / k:.4f}")
sonuclar.append(denetle("oyuncak: tutarsızlık 2/8 = 0.25", len(tutarsiz) / 8 == 0.25))

# ---------------------------------------------------------------- 5
print("\n=== 5. Rastgele karar tabanı ===")
p = 0.227                     # NeurIPS 2021 çift makalelerinin ortalama kabul oranı
D_rastgele = 2 * p * (1 - p)
print(f"p = {p}: 2p(1-p) = {D_rastgele:.6f}; P(B reddeder | A kabul) = 1-p = {1 - p:.3f}")
sonuclar.append(denetle("taban 0.351 (blog: %35,1) ± 0.0005", abs(D_rastgele - 0.351) < 0.0005))
print(f"oyuncak örnek için (p = 0.25): 2p(1-p) = {2 * 0.25 * 0.75:.4f}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Gürültü modeli: s = q + sigma*e, iki bağımsız kurul ===")


def tutarsizlik(sigma, p):
    """Analitik: D = 2(p - P(Z1>c, Z2>c)), rho = 1/(1+sigma^2), c = Phi^-1(1-p)."""
    rho = 1.0 / (1.0 + sigma ** 2)
    c = norm.ppf(1 - p)
    phi2 = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([c, c])
    ikisi = 1 - 2 * norm.cdf(c) + phi2
    return 2 * (p - ikisi)


def tutarsizlik_mc(sigma, p, n, rng):
    qq = rng.standard_normal(n)
    a = qq + sigma * rng.standard_normal(n)
    b = qq + sigma * rng.standard_normal(n)
    ka = a > np.quantile(a, 1 - p)
    kb = b > np.quantile(b, 1 - p)
    return np.mean(ka != kb)


rng = np.random.default_rng(TOHUM)
print(f"{'sigma':>6}{'rho':>8}{'analitik':>10}{'MC':>9}{'fark':>10}")
en_buyuk = 0.0
for sigma in [0.0, 0.5, 1.0, 2.0, 5.0]:
    an = tutarsizlik(sigma, p) if sigma > 0 else 0.0
    mc = tutarsizlik_mc(sigma, p, 400_000, rng)
    en_buyuk = max(en_buyuk, abs(an - mc))
    print(f"{sigma:>6.1f}{1 / (1 + sigma ** 2):>8.3f}{an:>10.4f}{mc:>9.4f}{an - mc:>10.5f}")
sonuclar.append(denetle(f"analitik ile MC farkı < 0.005 (en büyük {en_buyuk:.4f})", en_buyuk < 0.005))
sonuclar.append(denetle("sigma = 5'te analitik tabana yakın (< 0.02)", abs(tutarsizlik(5.0, p) - D_rastgele) < 0.02))

D_gozlem = 203 / 882
sigma_ayar = brentq(lambda s: tutarsizlik(s, p) - D_gozlem, 0.05, 20)
rho_ayar = 1 / (1 + sigma_ayar ** 2)
print(f"\nNeurIPS 2021 gözlemi D = 203/882 = {D_gozlem:.4f}")
print(f"modele ayar: sigma = {sigma_ayar:.3f}, rho = {rho_ayar:.3f}, gürültü payı 1-rho = {1 - rho_ayar:.3f}")
kosullu = D_gozlem / (2 * p)
print(f"P(B reddeder | A kabul) = D/(2p) = {kosullu:.4f} (blog: 0.506)")
sonuclar.append(denetle("D/(2p) blogdaki 0.506'ya 0.005 içinde", abs(kosullu - 0.506) < 0.005))

# ---------------------------------------------------------------- şekiller
sig = np.linspace(0.05, 4, 80)
D = [tutarsizlik(s, p) for s in sig]
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
ax.plot(sig, D, color="#1f5fbf", lw=2, label="model: D(σ), p = 0,227")
ax.axhline(D_rastgele, color="#c2571a", ls="--", label="rastgele karar: 2p(1−p) = 0,351")
ax.axhline(D_gozlem, color="#1a7f37", ls=":", label="NeurIPS 2021 gözlemi: 0,230")
ax.plot([sigma_ayar], [D_gozlem], "o", color="#1a7f37")
ax.set_xlabel("kurul gürültüsü σ (kalite std = 1)")
ax.set_ylabel("tutarsız karar oranı D")
ax.set_ylim(0, 0.4)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))   # ondalık virgül
ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("İki bağımsız kurulun karar tutarsızlığı")
fig.tight_layout()
fig.savefig(CIKTI / "0003_tutarsizlik_egrisi.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=120)
for i, (ad, son, karar, konf) in enumerate(takvim):
    y = len(takvim) - 1 - i
    ax.plot([g(son), g(karar)], [y, y], color="#1f5fbf", lw=6, solid_capstyle="butt")
    ax.plot([g(karar), g(konf)], [y, y], color="#c2571a", lw=6, solid_capstyle="butt")
    ax.plot([g(son)], [y], "k|", ms=12)
ax.set_yticks(range(len(takvim)))
ax.set_yticklabels([t[0] for t in reversed(takvim)])
ax.plot([], [], color="#1f5fbf", lw=6, label="son tarih → karar")
ax.plot([], [], color="#c2571a", lw=6, label="karar → ana oturum")
ax.legend(loc="upper right", fontsize=8)
ax.grid(axis="x", alpha=0.3)
ax.set_title("Resmî takvimler (Dates sayfaları)")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(CIKTI / "0003_takvim.png")
plt.close(fig)
print("\nşekiller: 0003_tutarsizlik_egrisi.png, 0003_takvim.png")
print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
