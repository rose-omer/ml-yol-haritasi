"""Ders 0031 — Yeniden tanıma (ReID).

Bölümler:
  1. Değerlendirici sıfırdan: CMC ve mAP, aynı kameradan eşleşmelerin dışlanması; elle örnekle, kaba döngüyle ve sklearn ile doğrulama
  2. Etiket yumuşatma: kayıp, gradyan (p - q) ve en iyi kayıp; BNNeck: BN sonrası ortalama kare norm
  3. Rastgele silme ve öğrenme oranı çizelgesi (ısınma + adım düşürme)
  4. Veri: MOT17 GT kutularından yaya kırpıntıları (Market-1501 yerine; kimlik = GT iz kimliği, kamera = dizi + zaman bloğu)
  5. ResNet-50 temel çizgisi: sıfır atış, standart, güçlü (-BNNeck), güçlü (BNNeck); Ders 0030'dan batch_hard
  6. BNNeck öznitelik ve uzaklık ablasyonu (ft / fi, Öklid / kosinüs), k-karşılıklı yeniden sıralama, alan kayması
  7. Şekiller: CMC, eğitim eğrileri, sorgu-galeri örnekleri
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0031_yeniden_tanima_reid.py
Tohum sabit. Veri: asama-5/veri/MOT17/train (FRCNN dizilerinin gt.txt ve img1). Ders 0030'dan batch_hard içe aktarılır.
"""
import ast
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import average_precision_score

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
MOT = KOD.parent / "veri" / "MOT17" / "train"
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True


def tohum(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def baslik(s):
    print("\n=== " + s + " ===")


def cek(dosya, adlar):
    """Önceki dersin betiğinden yalnız üst düzey işlevleri yükler (betik koşmaz)."""
    agac = ast.parse(Path(dosya).read_text(encoding="utf-8"))
    dugumler = [n for n in agac.body if isinstance(n, ast.FunctionDef) and n.name in adlar]
    ns = {"np": np, "torch": torch, "nn": nn, "F": F, "math": math, "torchvision": torchvision}
    exec(compile(ast.Module(dugumler, []), str(dosya), "exec"), ns)
    assert all(a in ns for a in adlar), adlar
    return ns


k30 = cek(KOD / "0030_metrik_ogrenme.py", ["uzaklik2", "uzaklik", "batch_hard"])
batch_hard = k30["batch_hard"]            # Ders 0030: çapa başına en zor pozitif ve negatif
tohum(0)
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, cihaz {cihaz}")

# ---------------------------------------------------------------------------
# 1. Değerlendirici: CMC ve mAP
# ---------------------------------------------------------------------------


def cmc_map(D, qid, gid, qcam, gcam, kmax=20):
    """D: (nq, ng) uzaklık, küçük = benzer. Aynı kimlik VE aynı kamera olan galeri öğeleri sorgu için çöptür (junk) ve
    sıralamadan çıkarılır. Geçerli eşleşmesi olmayan sorgu atlanır. Dönüş: CMC (kmax,), mAP, sayılan sorgu sayısı."""
    cmc = np.zeros(kmax)
    ap_listesi = []
    for i in range(len(qid)):
        gecerli = ~((gid == qid[i]) & (gcam == qcam[i]))
        sira = np.argsort(D[i][gecerli], kind="stable")
        esles = (gid[gecerli][sira] == qid[i]).astype(np.float64)
        R = esles.sum()
        if R == 0:
            continue
        ilk = int(np.argmax(esles))                       # ilk doğru eşleşmenin 0 tabanlı sırası
        cmc[ilk:] += 1.0                                  # k >= ilk+1 için rank-k = 1
        kum = np.cumsum(esles)
        ap_listesi.append(float((kum / np.arange(1, len(esles) + 1) * esles).sum() / R))   # AP = (1/R) sum_k P@k rel_k
    n = len(ap_listesi)
    return cmc[:kmax] / n, float(np.mean(ap_listesi)), n


def cmc_map_kaba(D, qid, gid, qcam, gcam):
    """Saf Python doğrulaması: tanımı sözcük sözcük uygular, sklearn average_precision_score ile karşılaştırır."""
    r1, aps, aps_sk = 0, [], []
    for i in range(len(qid)):
        liste = [(D[i][j], gid[j] == qid[i]) for j in range(len(gid)) if not (gid[j] == qid[i] and gcam[j] == qcam[i])]
        liste.sort(key=lambda t: t[0])
        if not any(h for _, h in liste):
            continue
        r1 += liste[0][1]
        hit, toplam, ap = 0, sum(h for _, h in liste), 0.0
        for k, (_, h) in enumerate(liste, 1):
            if h:
                hit += 1
                ap += hit / k
        aps.append(ap / toplam)
        aps_sk.append(average_precision_score([h for _, h in liste], [-d for d, _ in liste]))
    return r1 / len(aps), float(np.mean(aps)), float(np.mean(aps_sk))


baslik("1. Değerlendirici: elle örnek (7 galeri öğesi, 2 sorgu)")
gid_o = np.array([7, 3, 7, 7, 9, 4, 7])
gcam_o = np.array([2, 2, 1, 3, 1, 2, 2])
qid_o, qcam_o = np.array([7, 9]), np.array([1, 3])
D_o = np.array([[0.2, 0.3, 0.1, 0.5, 0.6, 0.7, 0.9],
                [0.2, 0.4, 0.5, 0.6, 0.45, 0.8, 0.9]])
cmc_o, map_o, n_o = cmc_map(D_o, qid_o, gid_o, qcam_o, gcam_o, kmax=4)
print("CMC(1..4) =", np.round(cmc_o, 4).tolist(), " mAP =", round(map_o, 4), " sorgu =", n_o)
r1_k, map_k, map_sk = cmc_map_kaba(D_o, qid_o, gid_o, qcam_o, gcam_o)
print(f"kaba döngü: rank-1 {r1_k:.4f}, mAP {map_k:.4f}; sklearn mAP {map_sk:.4f}")
assert abs(map_o - 0.5278) < 1e-4 and abs(map_k - map_o) < 1e-12 and abs(map_sk - map_o) < 1e-12
# Aynı kamera dışlanmazsa: sorgu 1'in kendi kamerasındaki 7 numaralı öğe (0,1) en başa geçer
cmc_h, map_h, _ = cmc_map(D_o, qid_o, gid_o, np.array([-1, -1]), gcam_o, kmax=4)
print("dışlama KAPALI: CMC(1..4) =", np.round(cmc_h, 4).tolist(), " mAP =", round(map_h, 4))

# ---------------------------------------------------------------------------
# 2. Etiket yumuşatma ve BNNeck sayıları
# ---------------------------------------------------------------------------


def ce_yumusak(logit, y, eps):
    """Kimlik kaybı, etiket yumuşatmalı (1903.07071 denklem 3): q_y = 1 - (N-1) eps / N, diğerleri eps / N."""
    N = logit.shape[1]
    q = torch.full_like(logit, eps / N)
    q.scatter_(1, y[:, None], 1.0 - (N - 1) * eps / N)
    return -(q * F.log_softmax(logit, dim=1)).sum(1).mean()


baslik("2a. Etiket yumuşatma elle örnek (N=4, eps=0,1, logit = 2, 1, 0, 0)")
z = torch.tensor([[2.0, 1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
y0 = torch.tensor([0])
q_el = torch.tensor([0.925, 0.025, 0.025, 0.025], dtype=torch.float64)
p_el = torch.softmax(z.detach(), 1)[0]
print("p =", np.round(p_el.numpy(), 5).tolist())
L_el = ce_yumusak(z, y0, 0.1)
L_el.backward()
print(f"L = {L_el.item():.5f}; autograd gradyan = {np.round(z.grad[0].numpy(), 5).tolist()}; p - q = {np.round((p_el - q_el).numpy(), 5).tolist()}")
print(f"torch label_smoothing ile fark: {abs(L_el.item() - F.cross_entropy(z.detach(), y0, label_smoothing=0.1).item()):.2e}")
assert torch.allclose(z.grad[0], p_el - q_el)
def ls_taban(N, eps=0.1):
    q_y, q_d = 1 - (N - 1) * eps / N, eps / N
    H = -(q_y * math.log(q_y) + (N - 1) * q_d * math.log(q_d))
    print(f"N={N}: en iyi kayıp H(q) = {H:.4f}, optimumda logit farkı = {math.log(q_y / q_d):.4f}")


ls_taban(4)
ls_taban(100)

baslik("2b. BNNeck: BN sonrası kare normun batch ortalaması")
ft_el = torch.tensor([[1.0, 2.0], [3.0, 0.0], [5.0, 4.0], [3.0, 6.0]])
bn_el = nn.BatchNorm1d(2, affine=False, eps=1e-12)
fi_el = bn_el(ft_el)
print("ortalama =", ft_el.mean(0).tolist(), " varyans (biased) =", ft_el.var(0, unbiased=False).tolist())
print("fi =", np.round(fi_el.detach().numpy(), 4).tolist())
print("kare norm =", np.round((fi_el ** 2).sum(1).detach().numpy(), 4).tolist(), " ortalama =", round(float((fi_el ** 2).sum(1).mean()), 6), "(= D = 2)")
ft_r = torch.randn(64, 2048) * 3.0 + 1.5
bn_r = nn.BatchNorm1d(2048)
print(f"rastgele 64 x 2048, BN eğitim kipi: ortalama kare norm = {float((bn_r(ft_r) ** 2).sum(1).mean()):.2f} (D = 2048; eps gamma = 1, beta = 0)")

xr = (torch.randn(64, 8, dtype=torch.float64) * 2 + 1).requires_grad_()
bn_g = nn.BatchNorm1d(8, affine=False, eps=1e-12).double()
xh = bn_g(xr)
g = torch.randn_like(xh)
xh.backward(g)
xh_d = xh.detach()
sig = (xr.detach().var(0, unbiased=False) + 1e-12).sqrt()
formul = (g - g.mean(0) - xh_d * (g * xh_d).mean(0)) / sig
print(f"BN gradyanı: autograd ile (g - ort(g) - xh * ort(g * xh)) / sigma farkı {float((xr.grad - formul).abs().max()):.2e}")
print(f"  gradyanın sütun ortalaması en çok {float(xr.grad.mean(0).abs().max()):.2e}; gradyan ile xh iç çarpımı en çok {float((xr.grad * xh_d).sum(0).abs().max()):.2e}")

# ---------------------------------------------------------------------------
# 3. Rastgele silme, öğrenme oranı çizelgesi, last stride
# ---------------------------------------------------------------------------


def rastgele_silme(x, gen, p=0.5, se=(0.02, 0.4), r1=0.3):
    """Rastgele silme (1903.07071 §3.2). x: (B,3,H,W). p olasılıkla, alanı S*U(se) ve en-boy oranı U(r1, 1/r1) olan
    bir dikdörtgen seçilir; sığmazsa yeniden çekilir (en çok 100 deneme). Bölge görüntünün kanal ortalamasıyla doldurulur."""
    B, _, H, W = x.shape
    silinen = torch.zeros(B)
    for b in range(B):
        if torch.rand(1, generator=gen).item() > p:
            continue
        for _ in range(100):
            alan = H * W * (se[0] + (se[1] - se[0]) * torch.rand(1, generator=gen).item())
            oran = r1 + (1 / r1 - r1) * torch.rand(1, generator=gen).item()
            h, w = int(round(math.sqrt(alan * oran))), int(round(math.sqrt(alan / oran)))
            if h < H and w < W:
                y0_ = int(torch.randint(0, H - h + 1, (1,), generator=gen))
                x0_ = int(torch.randint(0, W - w + 1, (1,), generator=gen))
                x[b, :, y0_:y0_ + h, x0_:x0_ + w] = x[b].mean(dim=(1, 2), keepdim=True)
                silinen[b] = h * w / (H * W)
                break
    return x, silinen


def lr_cizelge(t, T, lr0=3.5e-4, isinma=True):
    """1903.07071 §3.1: toplam T adımın T/12'sinde ısınma (0,1*lr0 -> lr0 doğrusal), T/3'te lr0/10, 7T/12'de lr0/100.
    Isınmasız standart temel çizgide ısınma yok, lr0 sabit başlar (düşürme noktaları aynı)."""
    w = T / 12
    if isinma and t < w:
        return lr0 * (0.1 + 0.9 * t / w)
    if t < T / 3:
        return lr0
    return lr0 / 10 if t < 7 * T / 12 else lr0 / 100


baslik("3a. Rastgele silme istatistiği (20000 örnek, 256 x 128)")
gen = torch.Generator().manual_seed(1)
xs = torch.zeros(2000, 3, 256, 128)
sil_hepsi = []
for _ in range(10):
    _, s = rastgele_silme(xs.clone(), gen)
    sil_hepsi.append(s)
s = torch.cat(sil_hepsi)
print(f"silinen örnek oranı {float((s > 0).float().mean()):.4f} (beklenen 0,5); silinen alan ortalaması {float(s.mean()):.4f}; "
      f"silinenler içinde {float(s[s > 0].mean()):.4f} (U(0,02; 0,4) ortalaması 0,21); en büyük {float(s.max()):.4f}")

baslik("3b. Öğrenme oranı çizelgesi (T = 840 adım)")
T_ISE = 840
for t in (0, 35, 69, 70, 279, 280, 489, 490, 839):
    print(f"t={t:3d}: ısınmalı {lr_cizelge(t, T_ISE):.3e}  ısınmasız {lr_cizelge(t, T_ISE, isinma=False):.3e}")

# ---------------------------------------------------------------------------
# 4. Veri: MOT17 yaya kırpıntıları
# ---------------------------------------------------------------------------
EGITIM_DIZI = ["04", "05", "10", "11", "13"]      # 04 ve 10 sabit; 05, 11, 13 hareketli kamera
TEST_DIZI = ["02", "09"]                          # eğitimde hiç görülmeyen iki sahne
ADIM = 8                                          # her 8. kare
BLOK, KENAR = 150, 20                             # kamera = dizi + 150 karelik zaman bloğu; blok kenarından 20 kare atılır
H_ST, W_ST = 256, 128


def gt_oku(dizi):
    a = np.loadtxt(MOT / f"MOT17-{dizi}-FRCNN" / "gt" / "gt.txt", delimiter=",")
    a = a[(a[:, 6] == 1) & (a[:, 7] == 1) & (a[:, 8] >= 0.5) & (a[:, 5] >= 48)]       # güvenilir yaya, görünürlük >= 0,5
    return a[(a[:, 0] % ADIM) == 0]


def veri_kur(dizi_listesi, kamera_blogu, tut_id=None, sinirla=24, seed=0):
    """Dönüş: uint8 (n,256,128,3), kimlik (dizi, id) anahtarı, kamera, kare. kamera_blogu: blok kenarındaki kareleri at."""
    X, anahtar, kam, kare = [], [], [], []
    for di, dizi in enumerate(dizi_listesi):
        gt = gt_oku(dizi)
        if kamera_blogu:
            poz = (gt[:, 0] - 1) % BLOK
            gt = gt[(poz >= KENAR) & (poz < BLOK - KENAR)]
        if tut_id is not None:
            gt = gt[np.isin(gt[:, 1], tut_id[dizi])]
        # kimlik (ve kamera) başına en çok `sinirla` kırpıntı; düzgün aralıklı seçim
        gruplar = {}
        for r in gt:
            c = int((r[0] - 1) // BLOK) if kamera_blogu else 0
            gruplar.setdefault((int(r[1]), c), []).append(r)
        secilen, onceki = [], -1
        for (i_d, c), rows in gruplar.items():
            if len(rows) > sinirla:
                rows = [rows[j] for j in np.linspace(0, len(rows) - 1, sinirla).astype(int)]
            secilen += [(r, c) for r in rows]
        for r, c in sorted(secilen, key=lambda t: t[0][0]):
            if r[0] != onceki:
                im = cv2.imread(str(MOT / f"MOT17-{dizi}-FRCNN" / "img1" / f"{int(r[0]):06d}.jpg"))[:, :, ::-1]
                onceki = r[0]
            x0, y0_ = max(int(r[2]), 0), max(int(r[3]), 0)
            x1, y1 = min(int(r[2] + r[4]), im.shape[1]), min(int(r[3] + r[5]), im.shape[0])
            if x1 - x0 < 8 or y1 - y0_ < 8:
                continue
            X.append(cv2.resize(im[y0_:y1, x0:x1], (W_ST, H_ST), interpolation=cv2.INTER_LINEAR))
            anahtar.append((dizi, int(r[1])))
            kam.append(di * 100 + c)
            kare.append(int(r[0]))
    return np.stack(X), anahtar, np.array(kam), np.array(kare)


def sorgu_sec(kid, kam, seed=0, n=2):
    """(kimlik, kamera) başına en çok n rastgele sorgu; yalnız başka kamerada da görünen kimlikler."""
    rng = np.random.RandomState(seed)
    sorgu = []
    for (i_d, c) in sorted({(a, b) for a, b in zip(kid, kam)}):
        ayni = np.where((kid == i_d) & (kam == c))[0]
        baska = ((kid == i_d) & (kam != c)).sum()
        if baska > 0:
            sorgu += rng.choice(ayni, min(n, len(ayni)), replace=False).tolist()
    return np.array(sorted(sorgu))


baslik("4. Veri kurulumu (MOT17 GT, FRCNN dizileri)")
t0 = time.time()
tum_idler = {d: sorted(set(gt_oku(d)[:, 1].astype(int))) for d in EGITIM_DIZI}
val_idler = {d: [i for j, i in enumerate(v) if j % 5 == 0] for d, v in tum_idler.items()}          # her 5. kimlik doğrulamaya
egt_idler = {d: [i for j, i in enumerate(v) if j % 5 != 0] for d, v in tum_idler.items()}
Xe, ke, _, _ = veri_kur(EGITIM_DIZI, False, egt_idler, sinirla=24)
Xv, kv, camv, _ = veri_kur(EGITIM_DIZI, True, val_idler, sinirla=16)
Xt, kt, camt, _ = veri_kur(TEST_DIZI, True, None, sinirla=16)
sozluk = {k: i for i, k in enumerate(sorted(set(ke)))}
ye = np.array([sozluk[k] for k in ke])
sozluk_v = {k: i for i, k in enumerate(sorted(set(kv)))}
yv = np.array([sozluk_v[k] for k in kv])
sozluk_t = {k: i for i, k in enumerate(sorted(set(kt)))}
yt = np.array([sozluk_t[k] for k in kt])
assert not (set(ke) & set(kv)) and not (set(ke) & set(kt)), "kimlik sızıntısı"
print(f"eğitim: {len(Xe)} kırpıntı, {len(sozluk)} kimlik, dizi {EGITIM_DIZI}")
print(f"doğrulama (aynı sahne, yeni kimlik): {len(Xv)} kırpıntı, {len(sozluk_v)} kimlik, {len(set(camv))} kamera")
print(f"test (yeni sahne, yeni kimlik): {len(Xt)} kırpıntı, {len(sozluk_t)} kimlik, {len(set(camt))} kamera, dizi {TEST_DIZI}")
print("kimlik kesişimi eğitim-doğrulama-test: 0")
ls_taban(len(sozluk))
sv, st = sorgu_sec(yv, camv), sorgu_sec(yt, camt)
print(f"sorgu sayısı: doğrulama {len(sv)}, test {len(st)}; kırpıntı başına {Xe.nbytes / len(Xe) / 1024:.0f} KB; veri kurma süresi {time.time() - t0:.1f} sn")

# ---------------------------------------------------------------------------
# 5. Model, eğitim
# ---------------------------------------------------------------------------
ORT = torch.tensor([0.485, 0.456, 0.406], device=cihaz).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=cihaz).view(1, 3, 1, 1)


class ReIDAg(nn.Module):
    """ResNet-50 (ImageNet) + GAP. stride1: layer4'ün adımı 1 (öznitelik haritası 8x4 -> 16x8). bnneck: ft -> BN -> fi -> FC (sapmasız)."""

    def __init__(self, n_sinif, stride1, bnneck):
        super().__init__()
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        if stride1:
            r.layer4[0].conv2.stride = (1, 1)
            r.layer4[0].downsample[0].stride = (1, 1)
        self.govde = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.bnneck = bnneck
        self.bn = nn.BatchNorm1d(2048) if bnneck else None
        self.fc = nn.Linear(2048, n_sinif, bias=not bnneck) if n_sinif else None
        if self.fc is not None:
            nn.init.kaiming_normal_(self.fc.weight)
            if self.fc.bias is not None:
                nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        h = self.govde(x)
        ft = h.mean(dim=(2, 3)).float()
        fi = self.bn(ft) if self.bnneck else ft
        return ft, fi, (self.fc(fi) if self.fc is not None else None)


def artir(xu8, gen, guclu):
    """xu8: (B,256,128,3) uint8 -> eğitim girdisi. 10 piksel sıfır dolgu + rastgele kırpma, yatay çevirme, normalize, rastgele silme."""
    x = xu8.to(cihaz, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    B = len(x)
    x = F.pad(x, (10, 10, 10, 10))
    oy = torch.randint(0, 21, (B,), generator=gen)
    ox = torch.randint(0, 21, (B,), generator=gen)
    cevir = torch.rand(B, generator=gen) < 0.5
    cikis = torch.stack([x[b, :, oy[b]:oy[b] + H_ST, ox[b]:ox[b] + W_ST] for b in range(B)])
    cikis[cevir.to(cihaz)] = cikis[cevir.to(cihaz)].flip(3)
    cikis = (cikis - ORT) / STD
    if guclu:
        cikis, _ = rastgele_silme(cikis, gen)
    return cikis.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def oznitelik(model, Xu8, bs=256):
    model.eval()
    ft_l, fi_l = [], []
    for i in range(0, len(Xu8), bs):
        x = torch.from_numpy(Xu8[i:i + bs]).to(cihaz).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - ORT) / STD).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ft, fi, _ = model(x)
        ft_l.append(ft.cpu())
        fi_l.append(fi.cpu())
    return torch.cat(ft_l).numpy(), torch.cat(fi_l).numpy()


def egit(ad, T, guclu, stride1, bnneck, isinma, ls_eps, P=16, K=4, marj=0.3, lr0=3.5e-4, seed=0):
    """Kimlik kaybı (CE, isteğe bağlı yumuşatma) + üçlü kayıp (Ders 0030 batch_hard, Öklid, marj 0,3).
    bnneck=False: iki kayıp da aynı f üzerinde; bnneck=True: üçlü kayıp ft'de, kimlik kaybı fi'de."""
    tohum(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = ReIDAg(len(sozluk), stride1, bnneck).to(cihaz).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    kim_idx = [np.where(ye == c)[0] for c in range(len(sozluk))]
    uygun = [c for c in range(len(sozluk)) if len(kim_idx[c]) >= K]
    Xe_t = torch.from_numpy(Xe)
    gecmis = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    for t in range(T):
        lr = lr_cizelge(t, T, lr0, isinma)
        for g in opt.param_groups:
            g["lr"] = lr
        kimlikler = rng.choice(uygun, P, replace=False)
        idx = np.concatenate([rng.choice(kim_idx[c], K, replace=False) for c in kimlikler])
        y = torch.from_numpy(np.repeat(np.arange(P), K)).to(cihaz)          # batch içi etiket (üçlü kayıp için yeter)
        yc = torch.from_numpy(ye[idx]).to(cihaz)                           # gerçek sınıf (kimlik kaybı için)
        x = artir(Xe_t[idx], gen, guclu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ft, fi, logit = model(x)
        L_id = ce_yumusak(logit.float(), yc, ls_eps) if ls_eps > 0 else F.cross_entropy(logit.float(), yc)
        L_uc, aktif = batch_hard(F.normalize(ft, dim=1), y, marj, kok=True)
        L = L_id + L_uc
        opt.zero_grad(set_to_none=True)
        L.backward()
        opt.step()
        if t % 20 == 0 or t == T - 1:
            gecmis.append((t, lr, float(L_id), float(L_uc), float(aktif)))
    sn = time.time() - t0
    print(f"[{ad}] {T} adım, {sn:.0f} sn ({T * P * K / sn:.0f} görüntü/sn), tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
          f"son kayıp: kimlik {gecmis[-1][2]:.3f}, üçlü {gecmis[-1][3]:.3f}")
    return model, np.array(gecmis)


def uzakliklar(qf, gf, tur):
    if tur == "kosinus":
        a, b = F.normalize(torch.from_numpy(qf), dim=1), F.normalize(torch.from_numpy(gf), dim=1)
        return (1 - a @ b.T).numpy()
    return torch.cdist(torch.from_numpy(qf), torch.from_numpy(gf)).numpy()


def olc(f, y, cam, sorgu, tur="kosinus", kmax=20):
    D = uzakliklar(f[sorgu], f, tur)
    return cmc_map(D, y[sorgu], y, cam[sorgu], cam, kmax)


# ---------------------------------------------------------------------------
# k-karşılıklı yeniden sıralama (Zhong ve ark. 2017; 1903.07071 Tablo 4'te "RK")
# ---------------------------------------------------------------------------


def yeniden_sirala(qf, gf, k1=20, k2=6, lam=0.3):
    """qf, gf: L2 normalli öznitelikler. d = karesel Öklid, satır en büyüğüne bölünmüş. Dönüş: (nq, ng) son uzaklık."""
    nq = len(qf)
    f = np.concatenate([qf, gf]).astype(np.float64)
    n = len(f)
    d = np.maximum(2.0 - 2.0 * f @ f.T, 0.0)
    d = d / d.max(1, keepdims=True)
    sira = np.argsort(d, axis=1, kind="stable")
    V = np.zeros((n, n))
    for i in range(n):
        ileri = sira[i, :k1 + 1]
        geri = sira[ileri, :k1 + 1]
        kr = ileri[np.where(geri == i)[0]]                                  # k-karşılıklı komşular R(i, k1)
        kre = kr
        for c in kr:
            c_ileri = sira[c, :int(round(k1 / 2)) + 1]
            c_geri = sira[c_ileri, :int(round(k1 / 2)) + 1]
            c_kr = c_ileri[np.where(c_geri == c)[0]]                        # R(c, k1/2)
            if len(np.intersect1d(c_kr, kr)) > 2.0 / 3.0 * len(c_kr):        # genişletme kuralı
                kre = np.append(kre, c_kr)
        kre = np.unique(kre)
        w = np.exp(-d[i, kre])
        V[i, kre] = w / w.sum()
    if k2 != 1:                                                              # yerel sorgu genişletme
        V = np.stack([V[sira[i, :k2]].mean(0) for i in range(n)])
    Vt = torch.from_numpy(V).to(cihaz)
    jac = torch.empty(nq, n - nq, dtype=torch.float64, device=cihaz)
    for i in range(nq):
        mn = torch.minimum(Vt[i][None, :], Vt[nq:]).sum(1)
        mx = torch.maximum(Vt[i][None, :], Vt[nq:]).sum(1)
        jac[i] = 1 - mn / mx
    return (jac.cpu().numpy() * (1 - lam) + d[:nq, nq:] * lam)


# ---------------------------------------------------------------------------
# 5-6. Koşular
# ---------------------------------------------------------------------------
baslik("5. Doğrulayıcı: gerçek özniteliklerde değerlendirici = kaba döngü = sklearn")
tohum(0)
m0 = ReIDAg(0, False, False).to(cihaz).to(memory_format=torch.channels_last)
ft0, _ = oznitelik(m0, Xv)
D_v = uzakliklar(ft0[sv], ft0, "kosinus")
c_a, m_a, n_a = cmc_map(D_v, yv[sv], yv, camv[sv], camv)
r1_b, m_b, m_c = cmc_map_kaba(D_v, yv[sv], yv, camv[sv], camv)
print(f"vektörel: rank-1 {c_a[0]:.6f}, mAP {m_a:.6f} ({n_a} sorgu); kaba: rank-1 {r1_b:.6f}, mAP {m_b:.6f}; sklearn mAP {m_c:.6f}")
assert abs(c_a[0] - r1_b) < 1e-12 and abs(m_a - m_b) < 1e-12 and abs(m_a - m_c) < 1e-9
c_x, m_x, _ = cmc_map(D_v, yv[sv], yv, np.full(len(sv), -1), camv)
print(f"aynı kamera dışlaması KAPALI (sorgu kendisini bulur): rank-1 {c_x[0]:.4f}, mAP {m_x:.4f}")
del m0
for s1 in (False, True):
    mm = ReIDAg(0, s1, False).to(cihaz)
    with torch.no_grad():
        hh = mm.govde(torch.zeros(1, 3, H_ST, W_ST, device=cihaz))
    print(f"last stride {2 - int(s1)}: 256 x 128 girdi için öznitelik haritası {tuple(hh.shape[1:])}")
    del mm
torch.cuda.empty_cache()

baslik("5b. Eğitim koşuları (hepsi 840 adım, P = 16, K = 4)")
sonuc = {}
feat = {}
m0 = ReIDAg(0, False, False).to(cihaz).to(memory_format=torch.channels_last)       # sıfır atış: ImageNet ağırlığı, ince ayar yok
feat["sıfır atış"] = {"v": oznitelik(m0, Xv), "t": oznitelik(m0, Xt)}
del m0
KOSULAR = [
    ("standart", dict(guclu=False, stride1=False, bnneck=False, isinma=False, ls_eps=0.0)),
    ("güçlü -BNNeck", dict(guclu=True, stride1=True, bnneck=False, isinma=True, ls_eps=0.1)),
    ("güçlü", dict(guclu=True, stride1=True, bnneck=True, isinma=True, ls_eps=0.1)),
]
gecmisler = {}
modeller = {}
for ad, kw in KOSULAR:
    m, g = egit(ad, T_ISE, **kw)
    gecmisler[ad] = g
    feat[ad] = {"v": oznitelik(m, Xv), "t": oznitelik(m, Xt)}
    if ad == "güçlü":
        modeller[ad] = m
    else:
        del m
    torch.cuda.empty_cache()

baslik("6a. Sonuçlar: rank-1 ve mAP (%)")
print(f"{'model':<16}{'öznitelik / uzaklık':<22}{'doğr. R1':>10}{'doğr. mAP':>11}{'test R1':>9}{'test mAP':>10}")
tablo = {}
ANA = {"sıfır atış": (0, "kosinus"), "standart": (0, "oklid"), "güçlü -BNNeck": (0, "oklid"), "güçlü": (1, "kosinus")}
for ad in ["sıfır atış", "standart", "güçlü -BNNeck", "güçlü"]:
    j, tur = ANA[ad]
    cv_, mv_, nv_ = olc(feat[ad]["v"][j], yv, camv, sv, tur)
    ct_, mt_, nt_ = olc(feat[ad]["t"][j], yt, camt, st, tur)
    tablo[ad] = (cv_, mv_, ct_, mt_)
    etiket = ("ft" if j == 0 else "fi") + " / " + ("kosinüs" if tur == "kosinus" else "Öklid")
    print(f"{ad:<16}{etiket:<22}{100 * cv_[0]:>10.2f}{100 * mv_:>11.2f}{100 * ct_[0]:>9.2f}{100 * mt_:>10.2f}")
print(f"sayılan sorgu: doğrulama {nv_}, test {nt_}")

baslik("6b. BNNeck ablasyonu (güçlü model, test): ft ve fi, Öklid ve kosinüs")
print(f"{'öznitelik':<12}{'uzaklık':<10}{'R1':>8}{'mAP':>8}")
for j, ad_f in ((0, "ft"), (1, "fi")):
    for tur in ("oklid", "kosinus"):
        c_, m_, _ = olc(feat["güçlü"]["t"][j], yt, camt, st, tur)
        print(f"{ad_f:<12}{'Öklid' if tur == 'oklid' else 'kosinüs':<10}{100 * c_[0]:>8.2f}{100 * m_:>8.2f}")
fi_t = feat["güçlü"]["t"][1]
print(f"fi'nin test kümesinde ortalama kare normu {float((fi_t ** 2).sum(1).mean()):.1f} (D = 2048; eğitim kipi BN ile 2048 olurdu, çıkarımda kayan istatistik kullanılır)")

baslik("6c. Yeniden sıralama (güçlü, fi, kosinüs; k1 = 20, k2 = 6, lambda = 0,3)")
t0 = time.time()
for ad_s, (yy, cc, ss, ff) in {"doğrulama": (yv, camv, sv, feat["güçlü"]["v"][1]), "test": (yt, camt, st, feat["güçlü"]["t"][1])}.items():
    fn = ff / np.linalg.norm(ff, axis=1, keepdims=True)
    c0, m0_, _ = cmc_map(uzakliklar(fn[ss], fn, "kosinus"), yy[ss], yy, cc[ss], cc)
    Dr = yeniden_sirala(fn[ss], fn)
    c1, m1_, _ = cmc_map(Dr, yy[ss], yy, cc[ss], cc)
    print(f"{ad_s}: öncesi R1 {100 * c0[0]:.2f}, mAP {100 * m0_:.2f}  ->  sonrası R1 {100 * c1[0]:.2f}, mAP {100 * m1_:.2f}")
    if ad_s == "test":
        c_rk_t = c1
print(f"yeniden sıralama süresi: {time.time() - t0:.1f} sn")

baslik("6d. Alan kayması: doğrulama (aynı sahne) ve test (yeni sahne), kimlikler her ikisinde yeni")
for ad in ["sıfır atış", "standart", "güçlü"]:
    cv_, mv_, ct_, mt_ = tablo[ad]
    print(f"{ad:<14} mAP doğrulama {100 * mv_:6.2f}  test {100 * mt_:6.2f}  fark {100 * (mv_ - mt_):+6.2f};  R1 doğrulama {100 * cv_[0]:6.2f}  test {100 * ct_[0]:6.2f}")

# ---------------------------------------------------------------------------
# 7. Şekiller
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for ad, r in (("sıfır atış", "tab:gray"), ("standart", "tab:blue"), ("güçlü -BNNeck", "tab:orange"), ("güçlü", "tab:green")):
    ax[0].plot(range(1, 21), 100 * tablo[ad][2], label=ad, color=r, marker="o", ms=3)
ax[0].plot(range(1, 21), 100 * c_rk_t, label="güçlü + yeniden sıralama", color="tab:red", marker="s", ms=3)
ax[0].set_xlabel("sıra k"); ax[0].set_ylabel("CMC (%)"); ax[0].set_title("Test: CMC eğrisi"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
for ad, r in (("standart", "tab:blue"), ("güçlü", "tab:green")):
    g = gecmisler[ad]
    ax[1].plot(g[:, 0], g[:, 3], color=r, label=f"{ad}: üçlü")
    ax[1].plot(g[:, 0], g[:, 2], color=r, ls="--", label=f"{ad}: kimlik")
ax[1].set_xlabel("adım"); ax[1].set_title("Eğitim kayıpları"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
ax[1].set_ylim(0, 6)
fig.tight_layout()
fig.savefig(CIKTI / "0031_cmc_egitim.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3))
tt = np.arange(T_ISE)
ax.plot(tt, [lr_cizelge(t, T_ISE) for t in tt], label="ısınmalı")
ax.plot(tt, [lr_cizelge(t, T_ISE, isinma=False) for t in tt], ls="--", label="ısınmasız")
ax.set_yscale("log"); ax.set_xlabel("adım"); ax.set_ylabel("öğrenme oranı"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(CIKTI / "0031_lr.png", dpi=130); plt.close(fig)

# sorgu - galeri örnekleri: güçlü model, test
fn = feat["güçlü"]["t"][1] / np.linalg.norm(feat["güçlü"]["t"][1], axis=1, keepdims=True)
rng = np.random.RandomState(3)
sec = rng.choice(st, 5, replace=False)
fig, ax = plt.subplots(5, 7, figsize=(8.4, 7.6))
for r, qi in enumerate(sec):
    gecerli = np.where(~((yt == yt[qi]) & (camt == camt[qi])))[0]
    d = 1 - fn[gecerli] @ fn[qi]
    ilk = gecerli[np.argsort(d)[:6]]
    ax[r, 0].imshow(Xt[qi]); ax[r, 0].set_title("sorgu", fontsize=8)
    for c, gi in enumerate(ilk, 1):
        ax[r, c].imshow(Xt[gi])
        dogru = yt[gi] == yt[qi]
        for s_ in ax[r, c].spines.values():
            s_.set_edgecolor("tab:green" if dogru else "tab:red"); s_.set_linewidth(3)
        ax[r, c].set_title(f"{c}. " + ("doğru" if dogru else "yanlış"), fontsize=8)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(CIKTI / "0031_sorgu_galeri.png", dpi=110); plt.close(fig)
print(f"\nşekiller kaydedildi; toplam süre {time.time() - t_bas:.0f} sn")
