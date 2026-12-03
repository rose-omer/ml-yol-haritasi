"""Ders 0030 — Metrik öğrenme: üçlü kayıp ve açısal marj.

Bölümler:
  1. Üçlü kayıp elle: kolay, yarı zor, zor negatif (FaceNet §3.1, denklem 1-4)
  2. Batch-hard: döngü, matris ve bütün üçlülerin kaba kuvvetle taranması aynı sayıyı verir
  3. Gradyan: üçlü kaybın çözümlenmiş gradyanı autograd ile; çöküş noktasında gradyan sıfır
  4. Açısal marj: hedef logit, CosFace ve ArcFace karar sınırı (ArcFace §3.1, denklem 2-4)
  5. ArcFace kaybı elle ve sıfırdan başlık; ölçek s'nin kayıp tabanı
  6. Vekil (Proxy-NCA) kaybı: batch içeriğinden bağımsızlık; batch-hard bağımlı
  7. CIFAR-100 açık küme: 50 görülen sınıfla eğit, 50 görülmeyen sınıfta ara
     Recall@K, mAP@R, doğrulama (AUC, TAR@FAR)
  8. UMAP haritası ve şekiller
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0030_metrik_ogrenme.py
Tohum sabit. Veri: asama-5/veri/cifar100_hf (CIFAR-100 parquet). Ders 0011'den kodlayici ve kosinus_lr içe aktarılır.
"""
import ast
import math
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOD.parent / "veri" / "cifar100_hf"
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
EPOCH = 12                      # her eğitim koşusunun epoch sayısı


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


k11 = cek(KOD / "0011_simclr_moco.py", ["kodlayici", "kosinus_lr"])
kodlayici, kosinus_lr = k11["kodlayici"], k11["kosinus_lr"]      # CIFAR için ResNet-18 (512 boyut), kosinüs LR
tohum(0)
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, cihaz {cihaz}")

# ---------------------------------------------------------------------------
# Kayıplar
# ---------------------------------------------------------------------------


def uzaklik2(e):
    """L2 normalli gömmelerde karesel Öklid uzaklığı: ||a-b||^2 = 2 - 2 cos."""
    return (2.0 - 2.0 * (e @ e.T)).clamp_min(0.0)


def ucluler_kaba(e, y, marj):
    """Tanım: bütün (çapa, pozitif, negatif) üçlülerini döngüyle tara. Dönüş: en kötü üçlü kaybının çapa ortalaması."""
    n = len(y)
    d2 = uzaklik2(e)
    toplam = 0.0
    for a in range(n):
        en_kotu = 0.0
        for p in range(n):
            if p == a or y[p] != y[a]:
                continue
            for q in range(n):
                if y[q] == y[a]:
                    continue
                en_kotu = max(en_kotu, float(d2[a, p] - d2[a, q] + marj))
        toplam += en_kotu
    return toplam / n


def uzaklik(e, kok):
    """kok=False: karesel uzaklık (FaceNet). kok=True: Öklid uzaklığı; sıfıra yakında gradyan sönmez (birim büyüklük)."""
    d2 = uzaklik2(e)
    return torch.sqrt(d2 + 1e-12) if kok else d2


def batch_hard(e, y, marj, kok=False):
    """Batch-hard: çapa başına en zor pozitif ve en zor negatif.
    L = ortalama_a [ max_p d(a,p) - min_n d(a,n) + marj ]_+. Dönüş: kayıp, etkin çapa oranı."""
    d2 = uzaklik(e, kok)
    ayni = y[:, None] == y[None, :]
    kendi = torch.eye(len(y), dtype=torch.bool, device=e.device)
    d_ap = d2.masked_fill(~(ayni & ~kendi), float("-inf")).amax(1)
    d_an = d2.masked_fill(ayni, float("inf")).amin(1)
    l = F.relu(d_ap - d_an + marj)
    return l.mean(), (l > 0).float().mean()


def yari_zor(e, y, marj, kok=False):
    """Yarı zor (FaceNet §3.2, denklem 4): her (çapa, pozitif) çifti için d_ap < d_an olan en yakın negatif.
    Böyle negatif yoksa en uzak negatif alınır. Bütün çapa-pozitif çiftlerinin ortalaması."""
    B = len(y)
    d2 = uzaklik(e, kok)
    ayni = y[:, None] == y[None, :]
    kendi = torch.eye(B, dtype=torch.bool, device=e.device)
    poz = ayni & ~kendi
    neg = ~ayni
    d_ap = d2[:, :, None]
    d_an = d2[:, None, :].expand(B, B, B)
    gecerli = neg[:, None, :] & (d_an > d_ap)
    en_kucuk = d_an.masked_fill(~gecerli, float("inf")).amin(2)
    en_buyuk = d2.masked_fill(~neg, float("-inf")).amax(1)[:, None].expand(B, B)
    d_n = torch.where(gecerli.any(2), en_kucuk, en_buyuk)
    l = F.relu(d2 - d_n + marj)[poz]
    return l.mean(), (l > 0).float().mean()


class AcisalBas(nn.Module):
    """Normalize softmax, CosFace ve ArcFace başlığı (ArcFace §3.1 denklem 2, 3, 4).
    hedef logit: softmax cos(t); cosface cos(t) - m; arcface cos(t + m). Bütün logitler s ile çarpılır."""

    def __init__(self, d, sinif, s, m, tur):
        super().__init__()
        self.W = nn.Parameter(torch.randn(sinif, d))
        self.s, self.m, self.tur = s, m, tur

    def forward(self, e, y):
        cos = (e @ F.normalize(self.W, dim=1).T).clamp(-1 + 1e-7, 1 - 1e-7)
        if self.tur == "cosface":
            hedef = cos - self.m
        elif self.tur == "arcface":
            phi = torch.cos(torch.acos(cos) + self.m)
            th, mm = math.cos(math.pi - self.m), math.sin(math.pi - self.m) * self.m
            hedef = torch.where(cos > th, phi, cos - mm)      # t + m > pi ise cos(t+m) artan olur: doğrusal sürüm
        else:
            hedef = cos
        bir_sicak = F.one_hot(y, cos.shape[1]).bool()
        return F.cross_entropy(self.s * torch.where(bir_sicak, hedef, cos), y)


def proxy_nca(e, y, P, s):
    """Proxy-NCA: L = -log( exp(-s d2(x,p_y)) / sum_{p != p_y} exp(-s d2(x,p)) ). Gömme ve vekil L2 normallidir."""
    p = F.normalize(P, dim=1)
    d2 = (2.0 - 2.0 * e @ p.T).clamp_min(0.0)
    bir_sicak = F.one_hot(y, P.shape[0]).bool()
    pay = -s * d2.gather(1, y[:, None]).squeeze(1)
    payda = torch.logsumexp((-s * d2).masked_fill(bir_sicak, float("-inf")), dim=1)
    return (payda - pay).mean()


# ---------------------------------------------------------------------------
# 1. Üçlü kayıp elle
# ---------------------------------------------------------------------------
baslik("1. Üçlü kayıp elle (çapa 0 derece, pozitif 40 derece, marj 0.2)")


def nokta(derece):
    r = math.radians(derece)
    return torch.tensor([math.cos(r), math.sin(r)], dtype=torch.float64)


a, p = nokta(0), nokta(40)
d_ap = float(((a - p) ** 2).sum())
print(f"d2(a,p) = 2 - 2 cos 40 = {d_ap:.4f}")
for ad, aci in [("kolay", 70), ("kolay sınırda", 50), ("yarı zor", 45), ("zor", 35)]:
    n = nokta(aci)
    d_an = float(((a - n) ** 2).sum())
    kayip = max(0.0, d_ap - d_an + 0.2)
    bolge = "kolay" if d_an >= d_ap + 0.2 else ("yarı zor" if d_an > d_ap else "zor")
    print(f"negatif {aci:3d} derece: d2(a,n) = {d_an:.4f}, d_ap - d_an + 0.2 = {d_ap - d_an + 0.2:+.4f}, kayıp = {kayip:.4f}, bölge = {bolge}")
print(f"yarı zor aralığı: d2(a,n) in ({d_ap:.4f}, {d_ap + 0.2:.4f})")

# ---------------------------------------------------------------------------
# 2. Batch-hard: P = 2 sınıf, K = 3 örnek
# ---------------------------------------------------------------------------
baslik("2. Batch-hard: elle örnek ve üç yolla doğrulama")
aci_el = [0, 30, 80, 60, 100, 150]                      # A: 0, 30, 80 derece; B: 60, 100, 150 derece
y_el = torch.tensor([0, 0, 0, 1, 1, 1])
e_el = torch.stack([nokta(t) for t in aci_el]).float()
d2_el = uzaklik2(e_el.double())
print("karesel uzaklık matrisi (sıra A0 A30 A80 B60 B100 B150):")
print(np.round(d2_el.numpy(), 4))
marj = 0.2
ayni_el = y_el[:, None] == y_el[None, :]
for i in range(6):
    pozlar = [j for j in range(6) if j != i and ayni_el[i, j]]
    negler = [j for j in range(6) if not ayni_el[i, j]]
    jp = max(pozlar, key=lambda j: d2_el[i, j])
    jn = min(negler, key=lambda j: d2_el[i, j])
    l = max(0.0, float(d2_el[i, jp] - d2_el[i, jn]) + marj)
    print(f"çapa {i} ({aci_el[i]:3d} derece): en zor pozitif {jp} (d2 {float(d2_el[i, jp]):.4f}), "
          f"en zor negatif {jn} (d2 {float(d2_el[i, jn]):.4f}), kayıp {l:.4f}")
kaba = ucluler_kaba(e_el.double(), y_el.tolist(), marj)
bh, etkin = batch_hard(e_el.double(), y_el, marj)
print(f"kaba kuvvet (3 x 2 x 3 = {6 * 2 * 3} üçlü): {kaba:.6f}")
print(f"batch_hard matris sürümü: {float(bh):.6f}, etkin çapa oranı {float(etkin):.3f}")
assert abs(kaba - float(bh)) < 1e-9
yz, yz_etkin = yari_zor(e_el.double(), y_el, marj)
print(f"yarı zor (her çapa-pozitif çifti için): {float(yz):.6f}, etkin çift oranı {float(yz_etkin):.3f}")
print("yarı zor, çift çift (çapa, pozitif -> seçilen negatif): d_ap, d_an, kayıp")
toplam_yz = 0.0
for ia in range(6):
    for ip in range(6):
        if ip == ia or y_el[ip] != y_el[ia]:
            continue
        neg_ler = [q for q in range(6) if y_el[q] != y_el[ia]]
        yari = [q for q in neg_ler if d2_el[ia, q] > d2_el[ia, ip]]
        iq = min(yari, key=lambda q: d2_el[ia, q]) if yari else max(neg_ler, key=lambda q: d2_el[ia, q])
        l = max(0.0, float(d2_el[ia, ip] - d2_el[ia, iq]) + marj)
        toplam_yz += l
        print(f"  ({ia}, {ip}) -> {iq}{'' if yari else ' (yarı zor yok: en uzak)'}: {float(d2_el[ia, ip]):.4f}, {float(d2_el[ia, iq]):.4f}, {l:.4f}")
assert abs(toplam_yz / 12 - float(yz)) < 1e-9
print(f"yarı zor döngü sürümü: {toplam_yz / 12:.6f} (matris sürümüyle aynı)")
Pq, Kq = 16, 8
print(f"PK batch (P={Pq}, K={Kq}): çapa {Pq * Kq}, üçlü sayısı PK(K-1)(P-1)K = {Pq * Kq * (Kq - 1) * (Pq - 1) * Kq}; P=2, K=3 için {2 * 3 * 2 * 1 * 3}")
# Bütün üçlüler: hepsinin ortalaması ve etkin üçlü sayısı
sayi = etkin_say = 0
toplam_l = 0.0
for ia in range(6):
    for ip in range(6):
        for iq in range(6):
            if ip == ia or y_el[ip] != y_el[ia] or y_el[iq] == y_el[ia]:
                continue
            l = max(0.0, float(d2_el[ia, ip] - d2_el[ia, iq]) + marj)
            sayi += 1
            etkin_say += l > 0
            toplam_l += l
print(f"bütün üçlüler: {sayi} üçlü, etkin {etkin_say}, ortalama kayıp {toplam_l / sayi:.4f}")

# ---------------------------------------------------------------------------
# 3. Gradyan
# ---------------------------------------------------------------------------
baslik("3. Üçlü kaybın gradyanı ve çöküş noktası")
tohum(0)
ca = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)       # çapa, pozitif, negatif (normalsiz)
L = F.relu(((ca[0] - ca[1]) ** 2).sum() - ((ca[0] - ca[2]) ** 2).sum() + 0.2)
L.backward()
A_, P_, N_ = ca.detach()
an = {"çapa": 2 * (N_ - P_), "pozitif": -2 * (A_ - P_), "negatif": 2 * (A_ - N_)}
print(f"kayıp {L.item():.4f} (etkin: gradyan sıfırdan farklı)")
for i, ad in enumerate(["çapa", "pozitif", "negatif"]):
    print(f"{ad:8s}: |autograd - çözümlenmiş| = {float((ca.grad[i] - an[ad]).abs().max()):.2e}")
z = torch.zeros(3, 4, dtype=torch.float64, requires_grad=True)         # a = p = n: çöküş
Lc = F.relu(((z[0] - z[1]) ** 2).sum() - ((z[0] - z[2]) ** 2).sum() + 0.2)
Lc.backward()
print(f"a = p = n (çöküş): kayıp {Lc.item():.4f} (= marj), gradyan normu {z.grad.norm().item():.1f}")

# ---------------------------------------------------------------------------
# 4. Açısal marj: hedef logit ve karar sınırı
# ---------------------------------------------------------------------------
baslik("4. Hedef logit ve karar sınırı (m = 0.5 ArcFace, m = 0.35 CosFace)")
m_arc, m_cos = 0.5, 0.35
print("teta  | softmax cos | CosFace cos-0.35 | ArcFace cos(teta+0.5)")
for t in [30, 45, 60, 90, 120]:
    r = math.radians(t)
    print(f"{t:3d}   | {math.cos(r):+.4f}     | {math.cos(r) - m_cos:+.4f}          | {math.cos(r + m_arc):+.4f}")
print(f"ArcFace m = {m_arc} radyan = {math.degrees(m_arc):.2f} derece")
print("ikili sınıflandırma: doğru sınıfa açı t1; karar sınırı t2 = ? (t2 - t1 = açısal boşluk, derece)")
print("t1    | softmax t2 | CosFace t2 (boşluk)  | ArcFace t2 (boşluk)")
for t1 in [0, 10, 30, 60, 80, 90]:
    r1 = math.radians(t1)
    c2 = math.degrees(math.acos(max(-1.0, math.cos(r1) - m_cos)))
    a2 = t1 + math.degrees(m_arc)
    print(f"{t1:3d}   | {t1:7.2f}    | {c2:7.2f} ({c2 - t1:5.2f})      | {a2:7.2f} ({a2 - t1:5.2f})")

# ---------------------------------------------------------------------------
# 5. ArcFace kaybı elle ve başlık; ölçek s
# ---------------------------------------------------------------------------
baslik("5. ArcFace kaybı: elle ve başlıkla; ölçek s")
s_el, m_el = 10.0, 0.5
aci_s = [40.0, 70.0, 100.0]                                  # sınıf 0 hedef; açılar derece
cos_s = [math.cos(math.radians(t)) for t in aci_s]
hedef_arc = math.cos(math.radians(aci_s[0]) + m_el)
hedef_cos = cos_s[0] - 0.35
kayip_elle = {}
for ad, h in [("normalize softmax", cos_s[0]), ("CosFace m=0.35", hedef_cos), ("ArcFace m=0.5", hedef_arc)]:
    pay = math.exp(s_el * h)
    payda = pay + sum(math.exp(s_el * c) for c in cos_s[1:])
    kayip_elle[ad] = -math.log(pay / payda)
    print(f"{ad:18s}: hedef logit {s_el * h:+.4f}, kayıp {kayip_elle[ad]:.4f}, hedef olasılık {pay / payda:.4f}")
# başlıkla: 3 sınıf, W satırları ve gömme açıları kurularak
# x = (1, 0); W satırları x'e 40, 70, 100 derece uzaklıkta
bas_deneme = {}
for tur, m in [("softmax", 0.0), ("cosface", 0.35), ("arcface", 0.5)]:
    b = AcisalBas(2, 3, s_el, m, tur)
    W = torch.tensor([[math.cos(math.radians(t)), math.sin(math.radians(t))] for t in aci_s])
    b.W.data = W.clone()
    bas_deneme[tur] = float(b(torch.tensor([[1.0, 0.0]]), torch.tensor([0])))
print("başlık sınıfı (AcisalBas): " + ", ".join(f"{k} {v:.4f}" for k, v in bas_deneme.items()))
assert abs(bas_deneme["softmax"] - kayip_elle["normalize softmax"]) < 1e-5
assert abs(bas_deneme["cosface"] - kayip_elle["CosFace m=0.35"]) < 1e-5
assert abs(bas_deneme["arcface"] - kayip_elle["ArcFace m=0.5"]) < 1e-5
print("başlık = elle hesap: üç kayıpta da fark < 1e-5")
# t + m > pi bölgesi: hedef logit artan olmasın
b = AcisalBas(2, 2, 1.0, 0.5, "arcface")
print("t + m > pi denetimi (hedef logit t arttıkça azalmalı): ", end="")
dizi = []
for t in [150.0, 160.0, 170.0, 175.0, 179.0]:
    b.W.data = torch.tensor([[math.cos(math.radians(t)), math.sin(math.radians(t))], [0.0, 1.0]])
    cosv = torch.tensor([[1.0, 0.0]]) @ F.normalize(b.W.data, dim=1).T
    th, mm = math.cos(math.pi - 0.5), math.sin(math.pi - 0.5) * 0.5
    c = cosv[0, 0].item()
    dizi.append(math.cos(math.radians(t) + 0.5) if c > th else c - mm)
print(" ".join(f"{v:+.4f}" for v in dizi), "| azalıyor:", all(dizi[i] > dizi[i + 1] for i in range(len(dizi) - 1)))
print("ölçek s ve kayıp tabanı (hedef cos = 1, diğer C-1 sınıf cos = -1): L_min = ln(1 + (C-1) e^{-2s})")
print("s     | C = 50   | C = 100")
for s in [1, 5, 10, 30, 64]:
    print(f"{s:3d}   | {math.log(1 + 49 * math.exp(-2 * s)):.6f} | {math.log(1 + 99 * math.exp(-2 * s)):.6f}")

# ---------------------------------------------------------------------------
# 6. Vekil kaybı batch'ten bağımsız, batch-hard bağımlı
# ---------------------------------------------------------------------------
baslik("6. Batch bağımlılığı: bir örneğin kaybı batch'e göre değişir mi")
tohum(0)
Pv = torch.randn(6, 8)
ev = F.normalize(torch.randn(12, 8), dim=1)
yv = torch.arange(6).repeat_interleave(2)
tek = proxy_nca(ev[:1], yv[:1], Pv, 8.0)
tam = [float(proxy_nca(ev[i:i + 1], yv[i:i + 1], Pv, 8.0)) for i in range(12)]
grup = proxy_nca(ev, yv, Pv, 8.0)
print(f"Proxy-NCA: örnek 0 tek başına {float(tek):.6f}; 12'li batch'te örnek 0 aynı terim {tam[0]:.6f}; "
      f"batch kaybı = örnek kayıplarının ortalaması: {float(grup):.6f} vs {np.mean(tam):.6f}")


def bh_ornek(e, y, i, marj):
    d2 = uzaklik2(e)
    ayni = y == y[i]
    poz = ayni.clone(); poz[i] = False
    return float(d2[i][~ayni].min()), max(0.0, float(d2[i][poz].max() - d2[i][~ayni].min() + marj))


d2v = uzaklik2(ev)
nv = (yv != yv[0]).nonzero().squeeze(1)
j_zor = int(nv[d2v[0][nv].argmin()])                         # örnek 0'ın en zor negatifi
tut = torch.tensor([k for k in range(12) if k != j_zor])      # o örnek batch'ten çıkarılır
mn1, bh1 = bh_ornek(ev, yv, 0, 1.0)
mn2, bh2 = bh_ornek(ev[tut], yv[tut], 0, 1.0)
tek2 = proxy_nca(ev[tut][:1], yv[tut][:1], Pv, 8.0)
print(f"batch-hard (marj 1.0): örnek 0'ın en yakın negatifi {mn1:.4f} (örnek {j_zor}); 12'li batch'te kayıp {bh1:.4f}")
print(f"  örnek {j_zor} batch'ten çıkınca: en yakın negatif {mn2:.4f}, kayıp {bh2:.4f}; Proxy-NCA terimi hâlâ {float(tek2):.6f}")

# ---------------------------------------------------------------------------
# 7. CIFAR-100 açık küme deneyi
# ---------------------------------------------------------------------------
baslik("7. CIFAR-100, açık küme: 50 sınıfla eğit, 50 görülmeyen sınıfta ara")


def cifar100_oku(ad):
    """CIFAR-100'ü parquet'ten okur (toronto.edu sunucusu çok yavaş; HF aynasından inen aynı veri). PNG baytları
    bir kez çözülür, .npz olarak önbelleğe yazılır. Etiket: ince sınıf (0-99, alfabetik, torchvision ile aynı)."""
    onbellek = VERI / f"{ad}.npz"
    if not onbellek.exists():
        import io
        import pyarrow.parquet as pq
        from PIL import Image
        t = pq.read_table(VERI / f"{ad}-00000-of-00001.parquet").to_pydict()
        x = np.stack([np.array(Image.open(io.BytesIO(r["bytes"])).convert("RGB")) for r in t["img"]])
        np.savez(onbellek, x=x, y=np.array(t["fine_label"]))
    d = np.load(onbellek)
    return torch.from_numpy(d["x"]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(d["y"]).long()


x_egitim, y_egitim = cifar100_oku("train")
x_test, y_test = cifar100_oku("test")
perm = np.random.RandomState(0).permutation(100)
gorulen, gorulmeyen = np.sort(perm[:50]), np.sort(perm[50:])
harita = torch.full((100,), -1, dtype=torch.long)
harita[torch.tensor(gorulen)] = torch.arange(50)
m_tr = harita[y_egitim] >= 0
x_tr, y_tr = x_egitim[m_tr].to(cihaz), harita[y_egitim[m_tr]].to(cihaz)          # 25000 görüntü, 50 sınıf
g_mask = harita[y_test] >= 0
x_gor, y_gor = x_test[g_mask].to(cihaz), y_test[g_mask].to(cihaz)               # görülen sınıfların test görüntüleri
x_yok, y_yok = x_test[~g_mask].to(cihaz), y_test[~g_mask].to(cihaz)             # görülmeyen 50 sınıf
print(f"eğitim {tuple(x_tr.shape)} (50 sınıf, sınıf başına {int((y_tr == 0).sum())}); "
      f"test görülen {tuple(x_gor.shape)}; test görülmeyen {tuple(x_yok.shape)}")
print(f"görülmeyen sınıflar (ilk 10 indeks): {gorulmeyen[:10].tolist()}; kesişim: {len(set(gorulen) & set(gorulmeyen))}")
ORT = torch.tensor([0.5071, 0.4865, 0.4409], device=cihaz).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762], device=cihaz).view(1, 3, 1, 1)


def artir(xu8):
    """GPU'da rastgele kırpma (4 piksel dolgu) ve yatay çevirme."""
    B = xu8.shape[0]
    x = (xu8.float() / 255 - ORT) / STD
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (B,), device=cihaz)
    ox = torch.randint(0, 9, (B,), device=cihaz)
    ar = torch.arange(32, device=cihaz)
    iy, ix = oy[:, None] + ar, ox[:, None] + ar
    x = xp[torch.arange(B, device=cihaz)[:, None, None], :, iy[:, :, None], ix[:, None, :]].permute(0, 3, 1, 2)
    cevir = torch.rand(B, 1, 1, 1, device=cihaz) < 0.5
    return torch.where(cevir, x.flip(3), x).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def gomme(f, proj, xu8, bs=1000):
    f.eval(); proj.eval()
    cikis = []
    for i in range(0, len(xu8), bs):
        x = ((xu8[i:i + bs].float() / 255 - ORT) / STD).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = f(x)
        cikis.append(F.normalize(proj(h.float()), dim=1))
    return torch.cat(cikis)


@torch.no_grad()
def degerlendir(e, y, K=(1, 2, 4, 8)):
    """Sorgu = galeri = test kümesi; sorgunun kendisi galeriden çıkarılır.
    Recall@K: ilk K komşuda en az bir aynı sınıf. mAP@R: R = sorgunun galerideki aynı sınıf sayısı,
    AP = (1/R) sum_{i<=R} P(i) rel(i). Doğrulama: bütün i<j çiftlerinin kosinüsü; AUC ve TAR@FAR."""
    n = len(y)
    S = e @ e.T
    Sk = S.clone(); Sk.fill_diagonal_(float("-inf"))
    R = int((y == y[0]).sum()) - 1
    idx = Sk.topk(max(max(K), R), dim=1).indices
    rel = (y[idx] == y[:, None])
    sonuc = {f"R@{k}": rel[:, :k].any(1).float().mean().item() * 100 for k in K}
    P = rel[:, :R].float().cumsum(1) / torch.arange(1, R + 1, device=e.device)
    sonuc["mAP@R"] = ((P * rel[:, :R].float()).sum(1) / R).mean().item() * 100
    ust = torch.triu(torch.ones(n, n, dtype=torch.bool, device=e.device), 1)
    sim, ayni = S[ust], (y[:, None] == y[None, :])[ust]
    sira = torch.empty(len(sim), dtype=torch.long, device=e.device)
    sira[sim.argsort()] = torch.arange(1, len(sim) + 1, device=e.device)
    npoz = int(ayni.sum()); nneg = len(sim) - npoz
    sonuc["AUC"] = ((sira[ayni].sum().item() - npoz * (npoz + 1) / 2) / (npoz * nneg)) * 100
    negs = sim[~ayni]
    esik = negs.kthvalue(int(len(negs) * (1 - 1e-3))).values
    sonuc["TAR@FAR=0.1%"] = (sim[ayni] > esik).float().mean().item() * 100
    sonuc["poz_cos"] = sim[ayni].mean().item()
    sonuc["neg_cos"] = negs.mean().item()
    sonuc["tum_cos"] = sim.mean().item()
    return sonuc


def egit(ad, kayip, epoch=EPOCH, P=16, K=8, lr=0.1, marj=0.2, s=30.0, m=0.5, kayit_ep=(), marj_isinma=0, yz_ep=0, kok=False):
    """kayip: 'batch_hard' | 'yari_zor' | 'softmax' | 'cosface' | 'arcface' | 'proxy'. PK örnekleme hepsinde aynı.
    marj_isinma: açısal marjı ilk bu kadar epoch'ta 0'dan m'ye doğrusal artır. yz_ep: batch_hard'ın ilk bu kadar epoch'u yarı zor."""
    tohum(0)
    f = kodlayici().to(cihaz).to(memory_format=torch.channels_last)
    proj = nn.Linear(512, 128).to(cihaz)
    bas = None
    if kayip in ("softmax", "cosface", "arcface"):
        bas = AcisalBas(128, 50, s, m, kayip).to(cihaz)
    elif kayip == "proxy":
        bas = nn.Module(); bas.W = nn.Parameter(torch.randn(50, 128, device=cihaz))
    gruplar = [{"params": list(f.parameters()) + list(proj.parameters()), "weight_decay": 5e-4}]
    if bas is not None:
        gruplar.append({"params": list(bas.parameters()), "weight_decay": 0.0})
    opt = torch.optim.SGD(gruplar, lr=lr, momentum=0.9, nesterov=True)
    adim_ep = len(y_tr) // (P * K)
    toplam = epoch * adim_ep
    sinif_idx = torch.stack([(y_tr == c).nonzero().squeeze(1) for c in range(50)])    # (50, 500)
    gunluk = {"kayip": [], "etkin": [], "r1": []}
    t0 = time.time()
    adim = 0
    for ep in range(epoch):
        f.train(); proj.train()
        kt, et = 0.0, 0.0
        for _ in range(adim_ep):
            for g in opt.param_groups:
                g["lr"] = kosinus_lr(adim, toplam, lr, adim_ep)
            sinif = torch.randperm(50, device=cihaz)[:P]
            sec = torch.rand(P, sinif_idx.shape[1], device=cihaz).argsort(1)[:, :K]
            idx = sinif_idx[sinif].gather(1, sec).reshape(-1)
            x, y = artir(x_tr[idx]), y_tr[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = f(x)
            e = F.normalize(proj(h.float()), dim=1)
            etkin = torch.tensor(float("nan"))
            if isinstance(bas, AcisalBas) and marj_isinma:
                bas.m = m * min(1.0, adim / (marj_isinma * adim_ep))
            if kayip == "batch_hard" and ep >= yz_ep:
                L, etkin = batch_hard(e, y, marj, kok)
            elif kayip in ("batch_hard", "yari_zor"):
                L, etkin = yari_zor(e, y, marj, kok)
            elif kayip == "proxy":
                L = proxy_nca(e, y, bas.W, s)
            else:
                L = bas(e, y)
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step()
            adim += 1
            kt += L.item(); et += float(etkin)
        gunluk["kayip"].append(kt / adim_ep); gunluk["etkin"].append(et / adim_ep)
        if (ep + 1) in kayit_ep or ep + 1 == epoch:
            gunluk["r1"].append((ep + 1, degerlendir(gomme(f, proj, x_yok), y_yok, K=(1,))["R@1"]))
    sure = time.time() - t0
    print(f"[{ad}] {epoch} epoch, {sure:.0f} sn, son kayıp {gunluk['kayip'][-1]:.4f}, "
          f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    return f, proj, gunluk


sonuclar, gunlukler, gommeler = {}, {}, {}
deneyler = [
    ("batch-hard karesel (marj 0.2)", "batch_hard", dict(marj=0.2)),
    ("batch-hard Öklid (marj 0.3)", "batch_hard", dict(marj=0.3, kok=True)),
    ("batch-hard Öklid (marj 0.3, lr 0.03)", "batch_hard", dict(marj=0.3, kok=True, lr=0.03)),
    ("yarı zor karesel (marj 0.2)", "yari_zor", dict(marj=0.2)),
    ("normalize softmax (s 30)", "softmax", dict(s=30.0, m=0.0)),
    ("CosFace (s 30, m 0.35)", "cosface", dict(s=30.0, m=0.35, marj_isinma=4)),
    ("ArcFace (s 30, m 0.5)", "arcface", dict(s=30.0, m=0.5, marj_isinma=4)),
    ("ArcFace (s 30, m 0.3)", "arcface", dict(s=30.0, m=0.3, marj_isinma=4)),
    ("Proxy-NCA (s 8)", "proxy", dict(s=8.0)),
]
for ad, tur, kw in deneyler:
    f, proj, gunluk = egit(ad, tur, kayit_ep=(3, 6, 9), **kw)
    e_yok = gomme(f, proj, x_yok)
    e_gor = gomme(f, proj, x_gor)
    sonuclar[ad] = (degerlendir(e_yok, y_yok), degerlendir(e_gor, y_gor, K=(1,)))
    gunlukler[ad] = gunluk
    gommeler[ad] = e_yok.cpu().numpy()
    del f, proj
    torch.cuda.empty_cache()

print("\nGörülmeyen 50 sınıf (açık küme), 5000 görüntü, sorgu = galeri (kendisi hariç); % cinsinden")
print(f"{'yöntem':32s} {'R@1':>6s} {'R@2':>6s} {'R@4':>6s} {'R@8':>6s} {'mAP@R':>6s} {'AUC':>6s} {'TAR@0.1%':>9s}")
for ad, (r, _) in sonuclar.items():
    print(f"{ad:32s} {r['R@1']:6.2f} {r['R@2']:6.2f} {r['R@4']:6.2f} {r['R@8']:6.2f} {r['mAP@R']:6.2f} "
          f"{r['AUC']:6.2f} {r['TAR@FAR=0.1%']:9.2f}")
print("\nKosinüs istatistikleri (görülmeyen sınıf): ortalama pozitif, negatif, tüm çiftler")
for ad, (r, _) in sonuclar.items():
    print(f"{ad:32s} poz {r['poz_cos']:+.3f}  neg {r['neg_cos']:+.3f}  tüm {r['tum_cos']:+.3f}")
print("\nGörülen sınıfların test görüntüleri (aynı 50 sınıf, eğitimde görülmemiş görüntü): R@1 ve fark")
for ad, (r, rg) in sonuclar.items():
    print(f"{ad:32s} görülen R@1 {rg['R@1']:6.2f}  görülmeyen R@1 {r['R@1']:6.2f}  fark {rg['R@1'] - r['R@1']:+6.2f}")

# ---------------------------------------------------------------------------
# 8. Şekiller: eğitim, hedef logit, UMAP
# ---------------------------------------------------------------------------
baslik("8. Şekiller")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
tt = np.linspace(0, 180, 361)
r_ = np.radians(tt)
ax[0].plot(tt, np.cos(r_), label="softmax: cos t")
ax[0].plot(tt, np.cos(r_) - 0.35, label="CosFace: cos t - 0.35")
ax[0].plot(tt, np.where(r_ + 0.5 <= np.pi, np.cos(r_ + 0.5), np.nan), label="ArcFace: cos(t + 0.5)")
ax[0].set_xlabel("açı t (derece)"); ax[0].set_ylabel("hedef logit / s"); ax[0].legend(); ax[0].set_title("Hedef logit eğrileri")
t1 = np.linspace(0, 90, 181)
ax[1].plot(t1, np.zeros_like(t1), label="softmax")
ax[1].plot(t1, np.degrees(np.arccos(np.clip(np.cos(np.radians(t1)) - 0.35, -1, 1))) - t1, label="CosFace m = 0.35")
ax[1].plot(t1, np.full_like(t1, math.degrees(0.5)), label="ArcFace m = 0.5")
ax[1].set_xlabel("doğru sınıfa açı t1 (derece)"); ax[1].set_ylabel("karar sınırı açısal boşluğu t2 - t1 (derece)")
ax[1].legend(); ax[1].set_title("İkili durumda açısal boşluk")
for ad, g in gunlukler.items():
    if g["r1"]:
        ax[2].plot([e for e, _ in g["r1"]], [v for _, v in g["r1"]], marker="o", label=ad)
ax[2].set_xlabel("epoch"); ax[2].set_ylabel("R@1 (%), görülmeyen sınıf"); ax[2].legend(fontsize=7); ax[2].set_title("Açık küme R@1")
fig.tight_layout(); fig.savefig(CIKTI / "0030_marj_egitim.png", dpi=110); plt.close(fig)
print("yazıldı: cikti/0030_marj_egitim.png")

try:
    import umap
    haritalayici = lambda z: umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(z)
    ad_harita = "UMAP"
except Exception as hata:                                    # umap-learn kurulu değilse t-SNE
    from sklearn.manifold import TSNE
    haritalayici = lambda z: TSNE(n_components=2, random_state=0, init="pca").fit_transform(z)
    ad_harita = f"t-SNE (umap yok: {type(hata).__name__})"
print("harita yöntemi:", ad_harita)
y_np = y_yok.cpu().numpy()
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
en_iyi = lambda anahtar: max((a for a in sonuclar if a.startswith(anahtar)), key=lambda a: sonuclar[a][0]["R@1"])
secilen = [en_iyi("batch-hard"), en_iyi("ArcFace")]
print("UMAP için seçilen (R@1 en yüksek):", secilen)
for k, ad in enumerate(secilen):
    xy = haritalayici(gommeler[ad])
    ax[k].scatter(xy[:, 0], xy[:, 1], c=np.searchsorted(gorulmeyen, y_np), cmap="nipy_spectral", s=3)
    ax[k].set_title(f"{ad}: {ad_harita}, görülmeyen 50 sınıf (R@1 {sonuclar[ad][0]['R@1']:.1f}%)")
    ax[k].set_xticks([]); ax[k].set_yticks([])
fig.tight_layout(); fig.savefig(CIKTI / "0030_umap.png", dpi=110); plt.close(fig)
print("yazıldı: cikti/0030_umap.png")
print(f"\ntoplam süre {time.time() - t_bas:.0f} sn")
