"""Ders 0023 — Tabular veride ağaçlar ve derin ağlar (tabular_agac_mlp).

Bölümler:
  1. Elle örnek: normalize test skoru, ortalama sıra, PLE ve periyodik kodlama, bölme kazancı
  2. Bilgisiz öznitelikte bölme kazancı: E[G] = sigma^2; k öznitelikte en büyük kazanç ln k gibi büyür
  3. Döndürmeye değişmez yöntemde bilgisiz öznitelik: OLS fazla riski sigma^2 p / (N - p - 1)
  4. Döndürmeye değişmezlik: SGD'li MLP döndürülmüş veride birebir aynı; Adam bozar; ağacın merdiveni
  5. Düzensiz hedef (1B): MLP, MLP-PLE, MLP-periyodik ve XGBoost
  6. Ana karşılaştırma: XGBoost ve MLP (Aşama 3, Ders 0025 döngüsü), eşit 20 denemelik Optuna bütçesi,
     5 tohum; üç görev; normalize test skoru ve ortalama sıra; süre
  7. Bilgisiz öznitelik ekleme (Grinsztajn ve ark. §5.3'ün küçük kopyası)
  8. Rastgele döndürme (Grinsztajn ve ark. §5.4'ün küçük kopyası)
Yalnız CPU, tohum sabit, veri indirmesiz. Grafikler PNG (kod/cikti/0023_*.png).
"""
import copy
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                  # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import optuna
import torch
import xgboost as xgb
from scipy.stats import special_ortho_group
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(4)                               # makinenin tamamını tutma
IS_PARCACIGI = 4                                       # XGBoost iş parçacığı: MLP ile aynı
BASLA = time.perf_counter()


# ================================================================= ortak yardımcılar
def normalize_skor(skor, havuz, q=0.10):
    """Grinsztajn ve ark. §3.4: üst = havuzdaki en iyi test skoru, alt = havuzun q kantili.
    (skor - alt) / (üst - alt): en iyi 1, alt çapa 0 olur."""
    ust, alt = np.max(havuz), np.quantile(havuz, q)    # np.quantile: doğrusal ara değer, konum (n-1) q
    return (skor - alt) / (ust - alt)


def ortalama_sira(tablo):
    """tablo[görev][model] = skor (büyük iyi). Her görevde 1 = en iyi; görevler üzerinden ortalama."""
    modeller = list(next(iter(tablo.values())).keys())
    siralar = {m: [] for m in modeller}
    for skorlar in tablo.values():
        sirali = sorted(modeller, key=lambda m: -skorlar[m])
        for r, m in enumerate(sirali, start=1):
            siralar[m].append(r)
    return {m: float(np.mean(v)) for m, v in siralar.items()}


def ple(x, b):
    """Gorishniy ve ark. 2022, Denklem 1: parçalı doğrusal kodlama. b = [b0, ..., bT] kutu sınırları."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    T = len(b) - 1
    e = np.empty((len(x), T))
    for t in range(1, T + 1):
        sol, sag = b[t - 1], b[t]
        oran = (x - sol) / (sag - sol)                 # "diğer durum": kutunun içinde doğrusal
        if t > 1:
            oran = np.where(x < sol, 0.0, oran)        # x < b_{t-1} ve t > 1 -> 0
        if t < T:
            oran = np.where(x >= sag, 1.0, oran)       # x >= b_t ve t < T -> 1
        e[:, t - 1] = oran
    return e


def bolme_kazanci(y_sol, y_sag):
    """Kare hatadaki düşüş: n_L n_R / n * (ortalama_L - ortalama_R)^2."""
    nl, nr = len(y_sol), len(y_sag)
    return nl * nr / (nl + nr) * (y_sol.mean() - y_sag.mean()) ** 2


# ================================================================= 1. Elle örnek
print("=== 1. Elle örnek ===")
havuz1 = np.array([0.70, 0.75, 0.76, 0.78, 0.79, 0.80, 0.82, 0.83, 0.84, 0.86, 0.87])
havuz2 = np.array([0.85, 0.90, 0.92, 0.93, 0.94, 0.95, 0.95, 0.96, 0.96, 0.97, 0.98])
son1 = {"XGB": 0.86, "MLP": 0.83, "LR": 0.78}
son2 = {"XGB": 0.95, "MLP": 0.97, "LR": 0.96}
print(f"görev 1: üst = {havuz1.max():.2f}, %10 kantil = {np.quantile(havuz1, 0.1):.4f}")
print(f"görev 2: üst = {havuz2.max():.2f}, %10 kantil = {np.quantile(havuz2, 0.1):.4f}")
norm1 = {m: normalize_skor(s, havuz1) for m, s in son1.items()}
norm2 = {m: normalize_skor(s, havuz2) for m, s in son2.items()}
for m in son1:
    print(f"  {m}: normalize {norm1[m]:.4f} ve {norm2[m]:.4f} -> ortalama {(norm1[m] + norm2[m]) / 2:.4f}")
sira_el = ortalama_sira({"g1": son1, "g2": son2})
print("ortalama sıra:", sira_el)
assert abs(norm1["XGB"] - 11 / 12) < 1e-12 and abs((norm1["XGB"] + norm2["XGB"]) / 2 - (norm1["MLP"] + norm2["MLP"]) / 2) < 1e-12
assert sira_el == {"XGB": 2.0, "MLP": 1.5, "LR": 2.5}
b_el = np.array([0.0, 1.0, 3.0, 6.0])
for x in (2.5, 7.0, -0.5):
    e = ple(x, b_el)[0]
    print(f"PLE(x = {x:4.1f}) = {e}  toplam (b_t - b_(t-1)) e_t = {np.diff(b_el) @ e:.4f}  (x - b0 = {x - b_el[0]:.4f})")
assert np.allclose(ple(2.5, b_el), [[1.0, 0.75, 0.0]])
v = 2 * np.pi * 0.25 * 1.0
print(f"periyodik: c = 0.25, x = 1 -> v = {v:.4f}, [sin v, cos v] = [{np.sin(v):.4f}, {np.cos(v):.4f}]")
g_el = bolme_kazanci(np.array([1.0, 2.0]), np.array([4.0, 5.0]))
sse = lambda a: ((a - a.mean()) ** 2).sum()            # noqa: E731
y4 = np.array([1.0, 2.0, 4.0, 5.0])
print(f"bölme kazancı: SSE önce {sse(y4):.1f}, sonra {sse(y4[:2]) + sse(y4[2:]):.1f}, formül {g_el:.1f}")
assert abs(g_el - 9.0) < 1e-12

# ================================================================= 2. Bilgisiz öznitelikte bölme kazancı
print("\n=== 2. Bölme kazancı: bilgisiz öznitelik (y, z'den bağımsız; sigma = 1) ===")
rng = np.random.default_rng(0)
n_dugum, TEKRAR = 200, 4000
y_mc = rng.normal(size=(TEKRAR, n_dugum))
G_sabit = np.array([bolme_kazanci(y[:80], y[80:]) for y in y_mc])   # sabit eşik: n_L = 80, n_R = 120
print(f"sabit eşik, E[G]: Monte Carlo {G_sabit.mean():.4f}  kuram sigma^2 = 1  (göreli hata {abs(G_sabit.mean() - 1):.4f})")
assert abs(G_sabit.mean() - 1) < 0.05


def en_iyi_esik_kazanci(y, z):
    """z'ye göre sırala; bütün eşiklerde (önek toplamı ile) kazancın en büyüğü. Ders 0004'teki tarama."""
    ys = y[np.argsort(z)]
    n = len(ys)
    nl = np.arange(5, n - 4)                           # her yaprakta en az 5 örnek
    s = np.cumsum(ys)[nl - 1]
    ort_l, ort_r = s / nl, (ys.sum() - s) / (n - nl)
    return np.max(nl * (n - nl) / n * (ort_l - ort_r) ** 2)


for k in (1, 8, 64):
    G_max = []
    for r in range(400):
        y = rng.normal(size=n_dugum)
        Z = rng.normal(size=(k, n_dugum))
        G_max.append(max(en_iyi_esik_kazanci(y, z) for z in Z))
    print(f"  k = {k:2d} bilgisiz öznitelik, eşik + öznitelik üstünden en büyük kazanç: ortalama {np.mean(G_max):6.3f}")
for n_d in (200, 50):
    nl = int(0.4 * n_d)
    print(f"  bilgili öznitelik (Delta = 0.5, n = {n_d}, n_L = {nl}): E[G] = n_L n_R/n Delta^2 + sigma^2 = "
          f"{nl * (n_d - nl) / n_d * 0.25 + 1:.3f}")

# ================================================================= 3. OLS'de bilgisiz öznitelik
print("\n=== 3. OLS fazla riski: E[(x0^T (b_hat - b))^2] = sigma^2 p / (N - p - 1)  (Gauss tasarım, N = 200) ===")
N_ols, d_bilgili = 200, 5
for k in (0, 20, 60, 120):
    p = d_bilgili + k
    beta = np.r_[np.ones(d_bilgili), np.zeros(k)]      # bilgisiz özniteliğin gerçek katsayısı 0
    risk = []
    for r in range(600):
        X = rng.normal(size=(N_ols, p))
        y = X @ beta + rng.normal(size=N_ols)
        b_hat = np.linalg.lstsq(X, y, rcond=None)[0]
        risk.append(((b_hat - beta) ** 2).sum())       # x0 ~ N(0, I) için E[(x0^T d)^2] = ||d||^2
    kuram = p / (N_ols - p - 1)
    print(f"  k = {k:3d}, p = {p:3d}: Monte Carlo {np.mean(risk):.4f}  kuram {kuram:.4f}  "
          f"yaklaşık p/N {p / N_ols:.4f}  göreli hata {abs(np.mean(risk) / kuram - 1):.3f}")
    assert abs(np.mean(risk) / kuram - 1) < 0.05

# ================================================================= 4. Döndürmeye değişmezlik
print("\n=== 4. Döndürmeye değişmezlik (float64, tam batch, 300 adım) ===")
torch.manual_seed(0)
Xd = torch.randn(256, 6, dtype=torch.float64)
yd = (Xd[:, 0] > 0.3).double()                         # eksene paralel kural: yalnız x1'e bağlı
R = torch.tensor(special_ortho_group.rvs(6, random_state=0), dtype=torch.float64)
Xr = Xd @ R.T                                          # her satır x' = R x
print("R ortogonal mi: ||R R^T - I|| =", f"{torch.linalg.norm(R @ R.T - torch.eye(6, dtype=torch.float64)).item():.2e}")


def kucuk_mlp():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 1)).double()


def egit_tam_batch(model, X, y, eniyileyici):
    kayip_fn = nn.BCEWithLogitsLoss()
    for _ in range(300):
        eniyileyici.zero_grad()
        kayip_fn(model(X).squeeze(-1), y).backward()
        eniyileyici.step()
    return model


for ad, kur in [("SGD + momentum + L2", lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9, weight_decay=1e-3)),
                ("Adam", lambda p: torch.optim.Adam(p, lr=0.01))]:
    m1, m2 = kucuk_mlp(), kucuk_mlp()                  # aynı başlangıç
    with torch.no_grad():
        m2[0].weight.copy_(m1[0].weight @ R.T)         # W' = W R^T: aynı fonksiyon, döndürülmüş girdi
    print(f"  {ad}: başlangıçta en büyük fark {(m1(Xd) - m2(Xr)).abs().max().item():.2e}", end="")
    egit_tam_batch(m1, Xd, yd, kur(m1.parameters()))
    egit_tam_batch(m2, Xr, yd, kur(m2.parameters()))
    fark = (m1(Xd) - m2(Xr)).abs().max().item()
    print(f"  ->  300 adım sonra {fark:.2e}")
    if ad.startswith("SGD"):
        assert fark < 1e-9
    else:
        assert fark > 1e-3
# Ağacın merdiveni: [0,1]^2'de x2 > x1 sınırı, k basamaklı eksene paralel yaklaşım
izg = (np.arange(2000) + 0.5) / 2000
A, B = np.meshgrid(izg, izg)
for k in (1, 4, 16):
    merdiven = np.floor(A * k) / k                     # basamak: x1'in sol kenarı
    hata = np.mean((B > A) != (B > merdiven))
    print(f"  merdiven k = {k:2d}: yanlış alan {hata:.5f}  kuram 1/(2k) = {1 / (2 * k):.5f}")
    assert abs(hata - 1 / (2 * k)) < 1e-3
U = rng.uniform(size=(4000, 2))
Ut = (np.arange(400 * 400) + 0.5)
Ut = np.c_[(Ut % 400) / 400, (Ut // 400) / 400]       # 400 x 400 test ızgarası
for yaprak in (2, 8, 32):
    h_eks = 1 - DecisionTreeClassifier(max_leaf_nodes=yaprak, random_state=0).fit(U, U[:, 0] > 0.5).score(Ut, Ut[:, 0] > 0.5)
    h_cap = 1 - DecisionTreeClassifier(max_leaf_nodes=yaprak, random_state=0).fit(U, U[:, 1] > U[:, 0]).score(Ut, Ut[:, 1] > Ut[:, 0])
    print(f"  ağaç, {yaprak:2d} yaprak: eksene paralel sınır hata {h_eks:.4f}   çapraz sınır hata {h_cap:.4f}")


# ================================================================= Aşama 3, Ders 0025 biçiminde MLP
class TabloVeri(Dataset):
    """i bir indeks listesi olabilir: tensör indekslemesi bütün batch'i tek işlemde döndürür."""
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class MLP(nn.Module):
    """Gorishniy ve ark. 2021, Denklem 1: MLP(x) = Linear(MLPBlock(...(MLPBlock(x)))),
    MLPBlock(x) = Dropout(ReLU(Linear(x))). İsteğe bağlı gömme katmanı önde."""
    def __init__(self, girdi, katman, genislik, p, gomme=None):
        super().__init__()
        self.gomme = gomme if gomme is not None else nn.Identity()
        bloklar, d = [], girdi
        for _ in range(katman):
            bloklar += [nn.Linear(d, genislik), nn.ReLU(), nn.Dropout(p)]
            d = genislik
        self.govde = nn.Sequential(*bloklar)
        self.kafa = nn.Linear(d, 1)                    # ikili sınıf: tek logit; regresyon: tek değer

    def forward(self, x):
        return self.kafa(self.govde(self.gomme(x))).squeeze(-1)


class Periyodik(nn.Module):
    """Gorishniy ve ark. 2022, Denklem 2: her öznitelik için concat[sin(2 pi c x), cos(2 pi c x)], c eğitilir."""
    def __init__(self, n_oz, k, sigma):
        super().__init__()
        self.c = nn.Parameter(sigma * torch.randn(n_oz, k))   # c ~ N(0, sigma)

    def forward(self, x):                              # x: (B, n_oz)
        v = 2 * torch.pi * self.c[None] * x[..., None]  # (B, n_oz, k): öznitelikler karışmaz
        return torch.cat([torch.sin(v), torch.cos(v)], -1).flatten(1)


def eniyileyici_kur(model, lr, wd):
    var = [p for p in model.parameters() if p.ndim >= 2]   # ağırlık matrisleri: sönüm
    yok = [p for p in model.parameters() if p.ndim < 2]     # sapmalar: sönüm yok
    return torch.optim.AdamW([{"params": var, "weight_decay": wd},
                              {"params": yok, "weight_decay": 0.0}], lr=lr)


def egit_epoch(model, yukleyici, kayip_fn, opt):
    model.train()                                      # dropout açık
    toplam, n = 0.0, 0
    for xb, yb in yukleyici:
        opt.zero_grad(set_to_none=True)                # 1) eski gradyanı temizle
        kayip = kayip_fn(model(xb), yb)                # 2-3) ileri geçiş ve skaler kayıp
        kayip.backward()                               # 4) geri geçiş
        opt.step()                                     # 5) güncelle
        toplam += kayip.item() * len(yb)
        n += len(yb)
    return toplam / n


@torch.no_grad()
def tahmin(model, X):
    model.eval()                                       # dropout kapalı
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy()


def mlp_egit(X_tr, y_tr, X_va, y_va, katman, genislik, p, lr, wd, tohum, gorev="sinif",
             gomme=None, epoch_en_cok=100, sabir=16, batch=256):
    """Erken durdurma: doğrulama kaybı sabir + 1 epoch iyileşmezse dur; en iyi durumu geri yükle (GOR §4.3)."""
    torch.manual_seed(tohum)
    model = MLP(X_tr.shape[1] if gomme is None else gomme_cikti(gomme, X_tr.shape[1]), katman, genislik, p, gomme)
    opt = eniyileyici_kur(model, lr, wd)
    kayip_fn = nn.BCEWithLogitsLoss() if gorev == "sinif" else nn.MSELoss()
    veri = TabloVeri(X_tr, y_tr)
    ornekleyici = BatchSampler(RandomSampler(veri, generator=torch.Generator().manual_seed(tohum)),
                               batch_size=batch, drop_last=False)   # karışık indeks listeleri üretir
    yukleyici = DataLoader(veri, sampler=ornekleyici, batch_size=None)   # batch_size=None: liste olduğu gibi gider
    Xv, yv = torch.as_tensor(X_va, dtype=torch.float32), torch.as_tensor(y_va, dtype=torch.float32)
    en_iyi, en_iyi_durum, bekle, e = np.inf, None, 0, 0
    for e in range(epoch_en_cok):
        egit_epoch(model, yukleyici, kayip_fn, opt)
        model.eval()
        with torch.no_grad():
            vk = kayip_fn(model(Xv), yv).item()
        if vk < en_iyi:
            en_iyi, en_iyi_durum, bekle = vk, copy.deepcopy(model.state_dict()), 0
        else:
            bekle += 1
            if bekle > sabir:
                break
    model.load_state_dict(en_iyi_durum)
    return model, e + 1


def gomme_cikti(gomme, n_oz):
    with torch.no_grad():
        return gomme(torch.zeros(1, n_oz)).shape[1]


# ================================================================= 5. Düzensiz hedef (1B)
print("\n=== 5. Düzensiz hedef (1B regresyon, 2000 eğitim örneği) ===")
rng = np.random.default_rng(1)


def f_duzensiz(x):
    """Basamaklı hedef: 10 düzensiz aralıkta sabit değerler (tabular kuralların 1B benzeri)."""
    sinir = np.array([0.07, 0.15, 0.31, 0.38, 0.52, 0.55, 0.71, 0.80, 0.93])
    deger = np.array([0.0, 1.0, -0.5, 1.5, 0.2, -1.0, 0.8, -0.3, 1.2, 0.1])
    return deger[np.searchsorted(sinir, x)]


x1 = rng.uniform(size=3000)
y1 = f_duzensiz(x1) + 0.1 * rng.normal(size=3000)
xtr, ytr, xva, yva = x1[:2000, None], y1[:2000], x1[2000:2500, None], y1[2000:2500]
xte = np.linspace(0, 1, 1001)[:, None]
yte = f_duzensiz(xte[:, 0])
sonuc_1b = {}
model = xgb.XGBRegressor(n_estimators=300, n_jobs=IS_PARCACIGI, random_state=0).fit(xtr, ytr)
sonuc_1b["XGBoost (varsayılan)"] = model.predict(xte)
ayar = dict(katman=3, genislik=128, p=0.0, lr=1e-3, wd=1e-5, tohum=0, gorev="reg", epoch_en_cok=150, sabir=20)
m, _ = mlp_egit(xtr, ytr, xva, yva, **ayar)
sonuc_1b["MLP"] = tahmin(m, xte)
kutu = np.quantile(xtr[:, 0], np.linspace(0, 1, 33))  # GOR22 §3.2.1: eşit kantilli 32 kutu
ple_tr, ple_va, ple_te = ple(xtr[:, 0], kutu), ple(xva[:, 0], kutu), ple(xte[:, 0], kutu)
m, _ = mlp_egit(ple_tr, ytr, ple_va, yva, **ayar)
sonuc_1b["MLP-PLE (32 kutu)"] = tahmin(m, ple_te)
m, _ = mlp_egit(xtr, ytr, xva, yva, gomme=Periyodik(1, 16, 3.0), **ayar)
sonuc_1b["MLP-periyodik (k=16)"] = tahmin(m, xte)
for ad, t in sonuc_1b.items():
    print(f"  {ad:22s} gürültüsüz hedefe RMSE {np.sqrt(np.mean((t - yte) ** 2)):.4f}")
fig, eks = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
for ax, (ad, t) in zip(eks, sonuc_1b.items()):
    ax.plot(xte[:, 0], yte, color="0.6", lw=2, label="gerçek f")
    ax.plot(xte[:, 0], t, color="C0" if "MLP" in ad else "C1", lw=1.3, label="tahmin")
    ax.set_title(f"{ad}\nRMSE {np.sqrt(np.mean((t - yte) ** 2)):.3f}", fontsize=10)
    ax.set_xlabel("x")
eks[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0023_duzensiz_hedef.png", dpi=130)
plt.close(fig)

# ================================================================= 6. Ana karşılaştırma
print("\n=== 6. Ana karşılaştırma: eşit bütçe (20 Optuna denemesi), 5 tohum ===")


def tabular_uret(n, rng):
    """Üretilmiş kredi benzeri veri: heterojen sayısal sütunlar, eksik değer, kategorik sütun, eşikli hedef."""
    yas = rng.integers(18, 81, n).astype(float)        # tam sayı
    gelir = rng.lognormal(10, 0.6, n)                  # sağa çarpık
    borc = rng.beta(2, 5, n)                           # [0, 1] oran
    kart = rng.poisson(2, n).astype(float)             # sayım
    sure = rng.exponential(24, n)                      # süre (ay)
    skor = rng.normal(650, 80, n)
    eksik = rng.uniform(size=n) < 0.08                 # %8 eksik
    bolge = rng.integers(0, 6, n)                      # 6 düzeyli kategorik
    sahip = (rng.uniform(size=n) < 0.4).astype(float)  # ikili
    logit = (1.4 * (yas < 25) + 1.1 * (borc > 0.45) - 1.2 * ((gelir > 30000) & (kart >= 3))
             + np.array([0.0, 0.6, -0.4, 0.9, -0.8, 0.2])[bolge]
             + np.where(eksik, 0.7, -0.8 * (skor > 700) + 0.6 * (skor < 560))
             + 0.8 * ((sure > 12) & (sure < 30)) - 0.5 * sahip - 0.6)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * logit))).astype(float)
    skor = np.where(eksik, np.nan, skor)
    sayisal = np.c_[yas, gelir, borc, kart, sure, skor, sahip]
    return sayisal, bolge, y


def hazirla(say_tr, kat_tr, say_ot, kat_ot, n_kat):
    """XGBoost: ham sayısal (NaN kalır) + one-hot kategorik (GOR §4.3).
    MLP ve LR: medyanla doldur + eksiklik göstergesi + QuantileTransformer (normal) + one-hot.
    Bütün dönüşümler yalnız eğitim kümesinde uydurulur (Ders 0011)."""
    oh = lambda k: np.eye(n_kat)[k]                    # noqa: E731
    xgb_tr = np.c_[say_tr, oh(kat_tr)]
    xgb_ot = [np.c_[s, oh(k)] for s, k in zip(say_ot, kat_ot)]
    medyan = np.nanmedian(say_tr, axis=0)
    eksik_sutun = np.isnan(say_tr).any(axis=0)
    def doldur(s):
        return np.c_[np.where(np.isnan(s), medyan, s), np.isnan(s[:, eksik_sutun]).astype(float)]
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(say_tr)),
                             random_state=0).fit(doldur(say_tr))
    nn_tr = np.c_[qt.transform(doldur(say_tr)), oh(kat_tr)]
    nn_ot = [np.c_[qt.transform(doldur(s)), oh(k)] for s, k in zip(say_ot, kat_ot)]
    return xgb_tr, xgb_ot, nn_tr, nn_ot


def gorev_uret(n_egitim, k_bilgisiz=0, tohum=0):
    rng = np.random.default_rng(tohum)
    say, kat, y = tabular_uret(6000, rng)
    if k_bilgisiz:                                     # GRI §5.3: standart Gauss, hedefle ilişkisiz
        say = np.c_[say, rng.normal(size=(len(y), k_bilgisiz))]
    i_tr, i_va, i_te = np.arange(n_egitim), np.arange(3600, 4800), np.arange(4800, 6000)
    xt, (xv, xs), nt, (nv, ns) = hazirla(say[i_tr], kat[i_tr], [say[i_va], say[i_te]], [kat[i_va], kat[i_te]], 6)
    return dict(xgb=(xt, xv, xs), nn=(nt, nv, ns), y=(y[i_tr], y[i_va], y[i_te]))


def meme_kanseri():
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_ot, y_tr, y_ot = train_test_split(X, y.astype(float), test_size=0.4, random_state=0, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_ot, y_ot, test_size=0.5, random_state=0, stratify=y_ot)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=len(X_tr), random_state=0).fit(X_tr)
    return dict(xgb=(X_tr, X_va, X_te), nn=tuple(qt.transform(a) for a in (X_tr, X_va, X_te)), y=(y_tr, y_va, y_te))


dogruluk = lambda y, logit: float(np.mean((logit > 0) == (y > 0.5)))   # noqa: E731

VARSAYILAN = {"XGB": dict(max_depth=6, learning_rate=0.3, subsample=1.0, colsample_bytree=1.0, min_child_weight=1.0,
                          reg_lambda=1.0, reg_alpha=0.0, gamma=0.0),
              "MLP": dict(katman=3, genislik=256, p=0.1, lr=1e-3, wd=1e-5),
              "LR": dict(C=1.0)}


def oneri(trial, model):
    """Arama uzayları: GOR Tablo 15 (MLP) ve Tablo 16 (XGBoost) uzaylarının CPU için daraltılmış hâli."""
    if model == "XGB":
        return dict(max_depth=trial.suggest_int("max_depth", 3, 10),
                    learning_rate=trial.suggest_float("learning_rate", 1e-2, 1.0, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    min_child_weight=trial.suggest_float("min_child_weight", 1e-3, 1e2, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 1e2, log=True),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 1e2, log=True),
                    gamma=trial.suggest_float("gamma", 1e-8, 1e2, log=True))
    if model == "MLP":
        return dict(katman=trial.suggest_int("katman", 1, 4),
                    genislik=trial.suggest_int("genislik", 16, 512, log=True),
                    p=trial.suggest_float("p", 0.0, 0.5),
                    lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                    wd=trial.suggest_float("wd", 1e-6, 1e-3, log=True))
    return dict(C=trial.suggest_float("C", 1e-4, 1e2, log=True))


def egit_skorla(model, ayar, veri, tohum):
    """Bir yapılandırmayı eğit; (doğrulama doğruluğu, test doğruluğu, saniye, boyut bilgisi) döndür."""
    y_tr, y_va, y_te = veri["y"]
    t0 = time.perf_counter()
    if model == "XGB":
        X_tr, X_va, X_te = veri["xgb"]
        m = xgb.XGBClassifier(n_estimators=2000, early_stopping_rounds=50, tree_method="hist",
                              eval_metric="logloss", n_jobs=IS_PARCACIGI, random_state=tohum, **ayar)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        lv, lt = m.predict(X_va, output_margin=True), m.predict(X_te, output_margin=True)
        boyut = f"{m.best_iteration + 1} ağaç"
    elif model == "MLP":
        X_tr, X_va, X_te = veri["nn"]
        m, ep = mlp_egit(X_tr, y_tr, X_va, y_va, tohum=tohum, **ayar)
        lv, lt = tahmin(m, X_va), tahmin(m, X_te)
        boyut = f"{sum(p.numel() for p in m.parameters())} parametre, {ep} epoch"
    else:
        X_tr, X_va, X_te = veri["nn"]
        m = LogisticRegression(max_iter=2000, **ayar).fit(X_tr, y_tr)
        lv, lt = m.decision_function(X_va), m.decision_function(X_te)
        boyut = "doğrusal"
    return dogruluk(y_va, lv), dogruluk(y_te, lt), time.perf_counter() - t0, boyut


def ara(model, veri, butce, tohum=0):
    """Optuna TPE; ilk deneme varsayılan yapılandırma (GRI §3.3). Seçim yalnız doğrulama doğruluğuyla.
    Test doğruluğu her denemede kaydedilir ama yalnız normalize skorun havuzu için kullanılır."""
    kayit = []
    def amac(trial):
        ayar = oneri(trial, model)
        sv, st, sn, _ = egit_skorla(model, ayar, veri, tohum)
        kayit.append((sv, st, sn))
        return sv
    calisma = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=tohum))
    calisma.enqueue_trial({"katman": 3, "genislik": 256, "p": 0.1, "lr": 1e-3, "wd": 1e-5} if model == "MLP" else
                          {"C": 1.0} if model == "LR" else
                          {"max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0,
                           "min_child_weight": 1.0, "reg_lambda": 1.0, "reg_alpha": 1e-8, "gamma": 1e-8})
    calisma.optimize(amac, n_trials=butce)
    return oneri(optuna.trial.FixedTrial(calisma.best_params), model), np.array(kayit)


BUTCE, TOHUMLAR = 20, (0, 1, 2, 3, 4)
gorevler = {"A-3600": lambda: gorev_uret(3600), "A-600": lambda: gorev_uret(600), "B-meme": meme_kanseri}
MODELLER = ("XGB", "MLP", "LR")
sonuc, havuzlar, kayitlar, sureler = {}, {}, {}, {}
for g_ad, g_fn in gorevler.items():
    veri = g_fn()
    n = [len(a) for a in veri["y"]]
    print(f"görev {g_ad}: eğitim/doğrulama/test = {n}, XGB girdi {veri['xgb'][0].shape[1]}, MLP girdi {veri['nn'][0].shape[1]}")
    sonuc[g_ad], havuz = {}, []
    for model in MODELLER:
        en_iyi, kayit = ara(model, veri, BUTCE)
        kayitlar[(g_ad, model)] = kayit
        havuz += list(kayit[:, 1])
        test = [egit_skorla(model, en_iyi, veri, t) for t in TOHUMLAR]
        ts = np.array([t[1] for t in test])
        sonuc[g_ad][model] = ts.mean()
        sureler[(g_ad, model)] = (kayit[:, 2].sum(), np.mean([t[2] for t in test]))
        print(f"  {model}: deneme {len(kayit)}, varsayılan doğrulama {kayit[0, 0]:.4f} test {kayit[0, 1]:.4f} | "
              f"en iyi doğrulama {kayit[:, 0].max():.4f} | 5 tohum test {ts.mean():.4f} ± {ts.std(ddof=1):.4f} "
              f"(ss/sqrt5 {ts.std(ddof=1) / np.sqrt(5):.4f}) | {test[0][3]}")
    havuzlar[g_ad] = np.array(havuz)
butceler = {m: [len(kayitlar[(g, m)]) for g in gorevler] for m in MODELLER}
print("bütçe eşit mi:", butceler, "->", len({b for v in butceler.values() for b in v}) == 1)
print("normalize test skoru (üst = havuzun en iyisi, alt = havuzun %10 kantili; havuz = 3 model x 20 deneme):")
norm = {g: {m: normalize_skor(sonuc[g][m], havuzlar[g]) for m in MODELLER} for g in gorevler}
for g in gorevler:
    print(f"  {g:7s}", "  ".join(f"{m} {norm[g][m]:6.3f}" for m in MODELLER),
          f"| üst {havuzlar[g].max():.4f} alt {np.quantile(havuzlar[g], 0.1):.4f}")
print("ortalama normalize skor:", {m: round(float(np.mean([norm[g][m] for g in gorevler])), 3) for m in MODELLER})
print("ortalama sıra (3 görev):", ortalama_sira(sonuc))
print("süre (saniye): arama toplamı / tek eğitim ortalaması")
for (g, m), (s_ara, s_tek) in sureler.items():
    print(f"  {g:7s} {m}: {s_ara:7.1f} / {s_tek:6.2f}")
fig, ax = plt.subplots(figsize=(7, 3.8))
for model, renk in (("XGB", "C1"), ("MLP", "C0"), ("LR", "C2")):
    k = kayitlar[("A-3600", model)]
    ax.plot(np.arange(1, BUTCE + 1), np.maximum.accumulate(k[:, 0]), color=renk, marker="o", ms=3, label=model)
ax.set_xlabel("deneme sayısı (1. deneme varsayılan)")
ax.set_ylabel("o ana kadarki en iyi doğrulama doğruluğu")
ax.set_title("A-3600: eşit bütçeyle arama eğrisi")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0023_arama_egrisi.png", dpi=130)
plt.close(fig)

# ================================================================= 7. Bilgisiz öznitelik ekleme
print("\n=== 7. Bilgisiz öznitelik ekleme (A-3600; her düzeyde 10 denemelik eşit arama, 3 tohum) ===")
K_LISTE, TOHUM3 = (0, 8, 24, 56), (0, 1, 2)
dusus = {m: [] for m in ("XGB", "MLP")}
for k in K_LISTE:
    veri = gorev_uret(3600, k_bilgisiz=k)
    satir = []
    for model in ("XGB", "MLP"):
        en_iyi, _ = ara(model, veri, 10)
        ts = np.array([egit_skorla(model, en_iyi, veri, t)[1] for t in TOHUM3])
        dusus[model].append((ts.mean(), ts.std(ddof=1)))
        satir.append(f"{model} {ts.mean():.4f} ± {ts.std(ddof=1):.4f}")
    print(f"  k = {k:2d} (toplam sayısal {7 + k:2d}): " + "   ".join(satir))
for model in ("XGB", "MLP"):
    d = [dusus[model][0][0] - s for s, _ in dusus[model]]
    print(f"  {model} skor düşüşü (k = 0'a göre): " + ", ".join(f"k={k}: {x:+.4f}" for k, x in zip(K_LISTE, d)))
fark_son = (dusus["MLP"][0][0] - dusus["MLP"][-1][0]) - (dusus["XGB"][0][0] - dusus["XGB"][-1][0])
print(f"  k = 56'da MLP düşüşü - XGB düşüşü = {fark_son:+.4f}  (> 0 ise MLP daha çok etkilenir: {fark_son > 0})")
fig, ax = plt.subplots(figsize=(7, 3.8))
for model, renk in (("XGB", "C1"), ("MLP", "C0")):
    o = np.array(dusus[model])
    ax.errorbar(K_LISTE, o[:, 0], yerr=o[:, 1], color=renk, marker="o", capsize=3, label=model)
ax.set_xlabel("eklenen bilgisiz öznitelik sayısı k")
ax.set_ylabel("test doğruluğu (3 tohum)")
ax.set_title("Bilgisiz öznitelik ekledikçe skor")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0023_bilgisiz_oznitelik.png", dpi=130)
plt.close(fig)

# ================================================================= 8. Rastgele döndürme
print("\n=== 8. Rastgele döndürme (A-3600, yalnız sayısal sütunlar Gauss'laştırılmış; varsayılan ayarlar, 3 tohum) ===")
veri = gorev_uret(3600)
X_tr, X_va, X_te = (a[:, :8] for a in veri["nn"])      # 7 sayısal + 1 eksiklik göstergesi (one-hot hariç)
Rg = special_ortho_group.rvs(8, random_state=1)
for ad, don in (("özgün", np.eye(8)), ("döndürülmüş", Rg)):
    v = dict(xgb=tuple(a @ don.T for a in (X_tr, X_va, X_te)), nn=tuple(a @ don.T for a in (X_tr, X_va, X_te)), y=veri["y"])
    satir = []
    for model in ("XGB", "MLP"):
        ts = np.array([egit_skorla(model, VARSAYILAN[model], v, t)[1] for t in TOHUM3])
        satir.append(f"{model} {ts.mean():.4f} ± {ts.std(ddof=1):.4f}")
    print(f"  {ad:12s} " + "   ".join(satir))

print(f"\ntoplam süre: {time.perf_counter() - BASLA:.1f} s")
