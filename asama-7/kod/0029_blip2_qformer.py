"""Ders 0029 — BLIP-2: Q-Former ile görüntüyü dil modeline bağlamak.

Bölümler:
  1. Üç dikkat maskesi (tek kipli, iki yönlü, çok kipli nedensel): kurma ve sayım.
  2. Küçük Q-Former benzeri modelde sızıntı denetimi (her maske için).
  3. Elle örnek: ITC (sorgular üzerinde max), ITM (sorgu ortalaması), zor negatif, ITG.
  4. Önceden eğitilmiş BLIP-2 (Salesforce/blip2-opt-2.7b, dil modeli 4-bit NF4): şekil denetimi,
     parametre sayımı, get_image_features ile elle hesabın eşitliği.
  5. Sıfır atışlı altyazı ve görsel soru-cevap (istem "Question: {} Answer:", ışın 5).
  6. 32 sorgunun bedeli: token, KV önbellek ve FLOP hesabı; yazı boyutuna göre okuma denemesi.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py ^
        asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0029_blip2_qformer.py
Çıktı: kod/cikti/0029_cikti.txt ve 0029_*.png. Tohum sabit. Tepe GPU belleği 6 GB altında.
"""
import math
import platform
import sys
import textwrap
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import transformers  # noqa: E402
from PIL import Image  # noqa: E402

KOK = Path(__file__).resolve().parent.parent            # asama-7/
CIKTI = KOK / "kod" / "cikti"
GORUNTU = KOK.parent / "asama-4" / "veri" / "opencv"
MODEL = "Salesforce/blip2-opt-2.7b"
CIKTI.mkdir(parents=True, exist_ok=True)


class Tee:
    """print çıktısını hem ekrana hem 0029_cikti.txt dosyasına yazar."""

    def __init__(self, yol):
        self.dosya = open(yol, "w", encoding="utf-8")
        self.ekran = sys.stdout

    def write(self, s):
        self.dosya.write(s)
        self.ekran.write(s)

    def flush(self):
        self.dosya.flush()
        self.ekran.flush()


sys.stdout = Tee(CIKTI / "0029_cikti.txt")


def denetle(ad, deger, esik):
    """deger <= esik ise GEÇTİ yazar; değilse betiği durdurur."""
    durum = "GEÇTİ" if deger <= esik else "KALDI"
    print(f"{ad}: {deger:.2e} (eşik {esik:g}) {durum}")
    if durum == "KALDI":
        raise SystemExit(1)


def esit(ad, a, b):
    durum = "GEÇTİ" if a == b else "KALDI"
    print(f"{ad}: {a} = {b} {durum}")
    if durum == "KALDI":
        raise SystemExit(1)


torch.manual_seed(0)
print(f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}")


# ---------------------------------------------------------------------------
# 1. Üç dikkat maskesi
# ---------------------------------------------------------------------------
def dikkat_maskeleri(K, T):
    """[sorgular; metin] dizisi için üç öz-dikkat maskesi. True: i. konum j. konuma bakabilir.

    Satır = bakan konum (sorgu ya da metin), sütun = bakılan konum.
    İlk K konum öğrenilebilir sorgulardır, sonraki T konum metin token'larıdır.
    """
    n = K + T
    q = torch.zeros(n, dtype=torch.bool)
    q[:K] = True                                    # sorgu konumları
    t = ~q                                          # metin konumları
    # ITC: tek kipli. Sorgu yalnız sorguya, metin yalnız metne bakar.
    tek_kipli = (q[:, None] & q[None, :]) | (t[:, None] & t[None, :])
    # ITM: iki yönlü. Herkes herkese bakar.
    iki_yonlu = torch.ones(n, n, dtype=torch.bool)
    # ITG: çok kipli nedensel. Sorgu yalnız sorguya; metin bütün sorgulara ve kendinden öncekilere.
    nedensel_metin = torch.tril(torch.ones(n, n, dtype=torch.bool))
    nedensel = (q[:, None] & q[None, :]) | (t[:, None] & q[None, :]) | (t[:, None] & t[None, :] & nedensel_metin)
    return {"tek_kipli (ITC)": tek_kipli, "iki_yonlu (ITM)": iki_yonlu, "nedensel (ITG)": nedensel}


def maske_yaz(m, K):
    etiket = [f"Q{i + 1}" for i in range(K)] + [f"T{i + 1}" for i in range(m.shape[0] - K)]
    print("      " + " ".join(f"{e:>3}" for e in etiket))
    for i, satir in enumerate(m):
        print(f"  {etiket[i]:>3} " + " ".join("  1" if v else "  ." for v in satir))


print("\n=== 1. Üç dikkat maskesi (K = 2 sorgu, T = 3 metin token'ı) ===")
K0, T0 = 2, 3
maskeler = dikkat_maskeleri(K0, T0)
for ad, m in maskeler.items():
    print(f"{ad}: izinli hücre = {int(m.sum())} / {m.numel()}")
    maske_yaz(m, K0)
for K_, T_ in [(2, 3), (32, 20)]:
    mm = dikkat_maskeleri(K_, T_)
    esit(f"K={K_}, T={T_} tek kipli sayım K^2+T^2", int(mm["tek_kipli (ITC)"].sum()), K_ ** 2 + T_ ** 2)
    esit(f"K={K_}, T={T_} iki yönlü sayım (K+T)^2", int(mm["iki_yonlu (ITM)"].sum()), (K_ + T_) ** 2)
    esit(f"K={K_}, T={T_} nedensel sayım K^2+TK+T(T+1)/2",
         int(mm["nedensel (ITG)"].sum()), K_ ** 2 + T_ * K_ + T_ * (T_ + 1) // 2)

fig, eksenler = plt.subplots(1, 3, figsize=(11, 3.9))
K1, T1 = 4, 5
for ax, (ad, m) in zip(eksenler, dikkat_maskeleri(K1, T1).items()):
    ax.imshow(m.numpy(), cmap="Blues", vmin=-0.3, vmax=1.2)
    etiket = [f"Q{i + 1}" for i in range(K1)] + [f"T{i + 1}" for i in range(T1)]
    ax.set_xticks(range(K1 + T1), etiket, fontsize=8)
    ax.set_yticks(range(K1 + T1), etiket, fontsize=8)
    ax.axhline(K1 - 0.5, color="crimson", lw=1)
    ax.axvline(K1 - 0.5, color="crimson", lw=1)
    ax.set_title(ad)
    ax.set_xlabel("bakılan konum (anahtar)")
eksenler[0].set_ylabel("bakan konum (sorgu satırı)")
fig.suptitle("Q-Former öz-dikkat maskeleri: koyu = izinli (K = 4 sorgu, T = 5 metin)")
fig.tight_layout()
fig.savefig(CIKTI / "0029_maskeler.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Küçük Q-Former benzeri model ve sızıntı denetimi
# ---------------------------------------------------------------------------
class MiniQFormerKatman(nn.Module):
    """Ortak öz-dikkat + (yalnız sorgular için) çapraz dikkat + iki ayrı FFN (sorgu ve metin)."""

    def __init__(self, d, h, capraz):
        super().__init__()
        self.h = h
        self.oz = nn.MultiheadAttention(d, h, batch_first=True, dtype=torch.float64)
        self.capraz = nn.MultiheadAttention(d, h, batch_first=True, dtype=torch.float64) if capraz else None
        self.ffn_sorgu = nn.Sequential(nn.Linear(d, 4 * d, dtype=torch.float64), nn.GELU(),
                                       nn.Linear(4 * d, d, dtype=torch.float64))
        self.ffn_metin = nn.Sequential(nn.Linear(d, 4 * d, dtype=torch.float64), nn.GELU(),
                                       nn.Linear(4 * d, d, dtype=torch.float64))
        self.n1 = nn.LayerNorm(d, dtype=torch.float64)
        self.n2 = nn.LayerNorm(d, dtype=torch.float64)
        self.n3 = nn.LayerNorm(d, dtype=torch.float64)

    def forward(self, x, X_goruntu, izin, K):
        # nn.MultiheadAttention'da attn_mask=True "bakamaz" demektir; bizim maskemizin tersi.
        a, _ = self.oz(self.n1(x), self.n1(x), self.n1(x), attn_mask=~izin)
        x = x + a
        q, t = x[:, :K], x[:, K:]
        if self.capraz is not None and K > 0:
            c, _ = self.capraz(self.n2(q), X_goruntu, X_goruntu)   # sorgu: Q-Former, anahtar/değer: görüntü
            q = q + c
        q = q + self.ffn_sorgu(self.n3(q))
        t = t + self.ffn_metin(self.n3(t))
        return torch.cat([q, t], dim=1)


class MiniQFormer(nn.Module):
    def __init__(self, K=4, d=16, h=2, M=4, V=50, d_goruntu=12):
        super().__init__()
        self.K = K
        self.sorgular = nn.Parameter(torch.randn(1, K, d, dtype=torch.float64) * 0.5)
        self.gomme = nn.Embedding(V, d, dtype=torch.float64)
        self.goruntu_izd = nn.Linear(d_goruntu, d, dtype=torch.float64)
        # HF Blip2QFormerLayer gibi: çift indisli katmanlarda çapraz dikkat (cross_attention_frequency = 2)
        self.katmanlar = nn.ModuleList([MiniQFormerKatman(d, h, capraz=(l % 2 == 0)) for l in range(M)])
        self.itm_bas = nn.Linear(d, 2, dtype=torch.float64)
        self.lm_bas = nn.Linear(d, V, dtype=torch.float64)

    def forward(self, goruntu, metin_id, izin, sorgu_var=True):
        B = metin_id.shape[0]
        X = self.goruntu_izd(goruntu)
        t = self.gomme(metin_id)
        K = self.K if sorgu_var else 0
        x = torch.cat([self.sorgular.expand(B, -1, -1)[:, :K], t], dim=1)
        for katman in self.katmanlar:
            x = katman(x, X, izin, K)
        return x


torch.manual_seed(0)
print("\n=== 2. Sızıntı denetimi: küçük Q-Former (K=4, T=6, d=16, M=4 katman, 2'si çapraz dikkatli) ===")
mq = MiniQFormer().eval()
Kq, Tq = 4, 6
goruntu = torch.randn(1, 9, 12, dtype=torch.float64)       # 9 "yama", 12 boyut
metin = torch.randint(0, 50, (1, Tq))
metin_b = metin.clone()
metin_b[0, 3] = (metin[0, 3] + 7) % 50                     # yalnız 4. metin token'ını (T4) değiştir
goruntu_b = goruntu + torch.randn_like(goruntu)
mk = dikkat_maskeleri(Kq, Tq)
with torch.no_grad():
    for ad, izin in mk.items():
        y0 = mq(goruntu, metin, izin)
        y_t = mq(goruntu, metin_b, izin)                    # metin değişti
        y_g = mq(goruntu_b, metin, izin)                    # görüntü değişti
        d_sorgu_metin = (y0[:, :Kq] - y_t[:, :Kq]).abs().max().item()
        d_metin_gor = (y0[:, Kq:] - y_g[:, Kq:]).abs().max().item()
        d_onceki = (y0[:, Kq:Kq + 3] - y_t[:, Kq:Kq + 3]).abs().max().item()   # T1..T3
        print(f"[{ad}] T4 değişince sorgu çıktısı farkı {d_sorgu_metin:.3e}; "
              f"T1..T3 farkı {d_onceki:.3e}; görüntü değişince metin çıktısı farkı {d_metin_gor:.3e}")
        if ad.startswith("tek"):
            denetle("  ITC: metin sorgulara sızmıyor", d_sorgu_metin, 1e-12)
            denetle("  ITC: görüntü metne sızmıyor", d_metin_gor, 1e-12)
        if ad.startswith("nedensel"):
            denetle("  ITG: metin sorgulara sızmıyor", d_sorgu_metin, 1e-12)
            denetle("  ITG: T4 önceki token'lara (T1..T3) sızmıyor", d_onceki, 1e-12)
            print(f"  ITG: görüntü metne sorgular üzerinden ulaşıyor (fark > 0 olmalı): {d_metin_gor > 1e-6}")
        if ad.startswith("iki"):
            print(f"  ITM: her yön açık (iki fark da > 0 olmalı): {d_sorgu_metin > 1e-6 and d_metin_gor > 1e-6}")

    # Neden sorgular ITG'de metne bakamaz? İki yönlü maskeyi ITG için kullanırsak gelecek sızar.
    izin_yanlis = mk["iki_yonlu (ITM)"].clone()
    izin_yanlis[Kq:, Kq:] = torch.tril(torch.ones(Tq, Tq, dtype=torch.bool))   # metin-metin nedensel kalsın
    y0 = mq(goruntu, metin, izin_yanlis)
    y_t = mq(goruntu, metin_b, izin_yanlis)
    d = (y0[:, Kq:Kq + 3] - y_t[:, Kq:Kq + 3]).abs().max().item()
    print(f"Yanlış maske (sorgular metne bakabiliyor, metin-metin nedensel): T4 değişince T1..T3 farkı {d:.3e}"
          f" -> sızıntı var: {d > 1e-6}")


# ---------------------------------------------------------------------------
# 3. Elle örnek: ITC, ITM, zor negatif, ITG
# ---------------------------------------------------------------------------
print("\n=== 3a. ITC elle örnek: B=2 görüntü, K=2 sorgu, d=2 ===")
Z = torch.tensor([[[1.0, 0.0], [0.6, 0.8]],          # görüntü 1: z11, z12
                  [[0.0, 1.0], [-0.6, 0.8]]], dtype=torch.float64, requires_grad=True)   # görüntü 2
Y = torch.tensor([[0.8, 0.6], [0.0, 1.0]], dtype=torch.float64)                          # metin y1, metin y2
t_olcek = 10.0                                   # logit ölçeği t = 1 / sıcaklık
sorgu_ben = torch.einsum("ikd,jd->ijk", Z, Y)          # [görüntü i, metin j, sorgu k]
print("sorgu-metin benzerlikleri z_ik . y_j:")
for i in range(2):
    for j in range(2):
        print(f"  görüntü {i + 1}, metin {j + 1}: {sorgu_ben[i, j].tolist()}")
S, argmax_k = sorgu_ben.max(dim=2)
print("S = max_k (görüntü x metin):", S.detach().tolist(), " seçilen sorgu (1'den):", (argmax_k + 1).tolist())
logit = t_olcek * S
hedef = torch.arange(2)
l_i2t = F.cross_entropy(logit, hedef, reduction="none")
l_t2i = F.cross_entropy(logit.t(), hedef, reduction="none")
L_itc = (l_i2t.mean() + l_t2i.mean()) / 2
print(f"görüntü->metin satır kayıpları: {[round(v, 6) for v in l_i2t.tolist()]}  ortalama {l_i2t.mean().item():.6f}")
print(f"metin->görüntü sütun kayıpları: {[round(v, 6) for v in l_t2i.tolist()]}  ortalama {l_t2i.mean().item():.6f}")
print(f"L_ITC = {L_itc.item():.6f}")
el_itc = 0.5 * (0.5 * (math.log1p(math.exp(-1.6)) + math.log1p(math.exp(-4.0)))
                + 0.5 * (math.log1p(math.exp(-3.6)) + math.log1p(math.exp(-2.0))))
denetle("elle formül ile fark", abs(L_itc.item() - el_itc), 1e-12)
L_itc.backward()
print("dL/dZ (görüntü 1):", [[round(v, 6) for v in r] for r in Z.grad[0].tolist()])
print("dL/dZ (görüntü 2):", [[round(v, 6) for v in r] for r in Z.grad[1].tolist()])
secilmeyen = []
for i in range(2):
    for k in range(2):
        if k not in argmax_k[i].tolist():
            secilmeyen.append(Z.grad[i, k].abs().max().item())
print(f"hiçbir metin için seçilmeyen sorgu sayısı: {len(secilmeyen)}")
denetle("seçilmeyen sorguların gradyanı (max yalnız kazanana geçer)", max(secilmeyen), 0.0)

print("\n=== 3b. ITM elle örnek: K=2 sorgu, sınıf logit'leri (eşleşmez, eşleşir) ===")
itm_logit = torch.tensor([[0.5, 2.5], [1.5, 0.5]], dtype=torch.float64, requires_grad=True)
ort = itm_logit.mean(dim=0)
L_itm = F.cross_entropy(ort[None], torch.tensor([1]))
p = F.softmax(ort, dim=0)
L_itm.backward()
print(f"ortalama logit: {ort.tolist()}  p(eşleşir) = {p[1].item():.6f}  L_ITM = {L_itm.item():.6f}")
print("dL/d(sorgu logit'i):", [[round(v, 6) for v in r] for r in itm_logit.grad.tolist()])
denetle("her sorgunun gradyanı (p - y)/K", (itm_logit.grad - (p - torch.tensor([0.0, 1.0]))[None] / 2)
        .abs().max().item(), 1e-15)

print("\n=== 3c. Zor negatif seçimi: B=3, benzerlik satırı (görüntü 1) [0.9, 0.7, 0.2] ===")
s_satir = torch.tensor([0.9, 0.7, 0.2], dtype=torch.float64)
for t_ in [2.0, 10.0]:
    w = F.softmax(t_ * s_satir, dim=0).clone()
    w[0] = 0.0                                   # pozitif çift örneklenmez
    w = w / w.sum()
    print(f"t={t_:g}: negatif olasılıkları (metin 2, metin 3) = {[round(v, 6) for v in w[1:].tolist()]}")
g = torch.Generator().manual_seed(0)
w = F.softmax(2.0 * s_satir, dim=0).clone()
w[0] = 0.0
w = w / w.sum()
ornek = torch.multinomial(w, 200000, replacement=True, generator=g)
frek = torch.bincount(ornek, minlength=3).double() / 200000
print(f"t=2, 200 000 örnek: frekans (metin 2, metin 3) = {[round(v, 4) for v in frek[1:].tolist()]}")
denetle("frekans ile olasılık farkı", (frek - w).abs().max().item(), 5e-3)
# BCE gradyan büyüklüğü |p - y|: kolay negatifte p(eşleşir) ~ 0, zor negatifte büyük.
for ad, logit_ in [("kolay negatif", -4.0), ("zor negatif", 0.5)]:
    pp = 1 / (1 + math.exp(-logit_))
    print(f"{ad}: p(eşleşir)={pp:.6f}, kayıp={-math.log(1 - pp):.6f}, |dL/dlogit|={pp:.6f}")

print("\n=== 3d. Küçük modelde üç kayıp (B=4, aynı parametreler, üç maske) ===")
torch.manual_seed(1)
B = 4
gor = torch.randn(B, 9, 12, dtype=torch.float64)
DEC, CLS = 1, 0
metin_id = torch.randint(2, 50, (B, Tq))
mk = dikkat_maskeleri(Kq, Tq)
# ITC: tek kipli maske; görüntü = sorgu çıktıları, metin = [CLS] çıktısı. Metin kolu sorgusuz da çalışabilir.
girdi_cls = metin_id.clone()
girdi_cls[:, 0] = CLS
y = mq(gor, girdi_cls, mk["tek_kipli (ITC)"])
z = F.normalize(y[:, :Kq], dim=-1)
tv = F.normalize(y[:, Kq], dim=-1)
S4 = torch.einsum("ikd,jd->ijk", z, tv).max(dim=2).values / 0.07                 # t = 1/0.07 (BLIP geleneği)
L1 = (F.cross_entropy(S4, torch.arange(B)) + F.cross_entropy(S4.t(), torch.arange(B))) / 2
y_sorgusuz = mq(gor, girdi_cls, mk["tek_kipli (ITC)"][Kq:, Kq:], sorgu_var=False)
denetle("ITC metin kolu: sorgulu ve sorgusuz [CLS] çıktısı farkı", (y[:, Kq] - y_sorgusuz[:, 0]).abs().max().item(),
        1e-12)
# ITM: iki yönlü maske; pozitif çiftler + her görüntüye kaydırılmış (negatif) metin
negatif = torch.roll(girdi_cls, 1, dims=0)
yp = mq(gor, girdi_cls, mk["iki_yonlu (ITM)"])
yn = mq(gor, negatif, mk["iki_yonlu (ITM)"])
lg = torch.cat([mq.itm_bas(yp[:, :Kq]).mean(1), mq.itm_bas(yn[:, :Kq]).mean(1)])
L2 = F.cross_entropy(lg, torch.cat([torch.ones(B), torch.zeros(B)]).long())
# ITG: nedensel maske; ilk token [DEC], hedef bir sonraki token
girdi_dec = metin_id.clone()
girdi_dec[:, 0] = DEC
yg = mq(gor, girdi_dec, mk["nedensel (ITG)"])
lm = mq.lm_bas(yg[:, Kq:-1])                                  # T1..T5 konumları T2..T6'yı tahmin eder
L3 = F.cross_entropy(lm.reshape(-1, 50), girdi_dec[:, 1:].reshape(-1))
print(f"L_ITC = {L1.item():.4f} (rastgele model; ln B = {math.log(B):.4f})")
print(f"L_ITM = {L2.item():.4f} (ln 2 = {math.log(2):.4f})")
print(f"L_ITG = {L3.item():.4f} (ln V = {math.log(50):.4f})")
toplam = L1 + L2 + L3
toplam.backward()
print(f"toplam kayıp {toplam.item():.4f}; sorgu parametresine gradyan normu {mq.sorgular.grad.norm().item():.4f}")


# ---------------------------------------------------------------------------
# 4. Önceden eğitilmiş BLIP-2: şekil ve parametre denetimi
# ---------------------------------------------------------------------------
print("\n=== 4. BLIP-2 (Salesforce/blip2-opt-2.7b): şekil ve parametre denetimi ===")
from transformers import (AutoProcessor, Blip2ForConditionalGeneration,  # noqa: E402
                          BitsAndBytesConfig, OPTForCausalLM)
import bitsandbytes  # noqa: E402

print(f"bitsandbytes {bitsandbytes.__version__}")
aygit = torch.device("cuda")
print(f"GPU: {torch.cuda.get_device_name(0)}")
t0 = time.time()
islemci = AutoProcessor.from_pretrained(MODEL)
nicem = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
    # Yalnız dil modeli 4-bit; ViT-g, Q-Former ve izdüşüm fp16/fp32 kalır.
    llm_int8_skip_modules=["vision_model", "qformer", "language_projection", "query_tokens", "lm_head"],
)
model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL, quantization_config=nicem, dtype=torch.float16, device_map={"": 0})
model.eval()
print(f"yükleme süresi: {time.time() - t0:.1f} s; yüklemeden sonra GPU belleği "
      f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB")

cfg = model.config
qc = cfg.qformer_config
print(f"num_query_tokens = {cfg.num_query_tokens}; Q-Former: {qc.num_hidden_layers} katman, d = {qc.hidden_size}, "
      f"{qc.num_attention_heads} başlık, cross_attention_frequency = {qc.cross_attention_frequency}, "
      f"encoder_hidden_size = {qc.encoder_hidden_size}")
capraz = [i for i, k in enumerate(model.qformer.encoder.layer) if k.has_cross_attention]
print(f"çapraz dikkatli katmanlar: {capraz} ({len(capraz)} / {qc.num_hidden_layers})")
vc, tc = cfg.vision_config, cfg.text_config
print(f"görü kodlayıcı: {vc.num_hidden_layers} katman, d = {vc.hidden_size}, görüntü {vc.image_size}, "
      f"yama {vc.patch_size}; dil modeli: {tc.model_type}, {tc.num_hidden_layers} katman, d = {tc.hidden_size}, "
      f"V = {tc.vocab_size}")


def say(mod):
    return sum(p.numel() for p in mod.parameters())


n_vit = say(model.vision_model)
n_qf = say(model.qformer)
n_sorgu = model.query_tokens.numel()
n_izd = say(model.language_projection)
with torch.device("meta"):
    n_lm = say(OPTForCausalLM(tc))              # 4-bit tensörler paketli sayılır; tam sayıyı meta modelden al
egitilen = n_qf + n_sorgu + n_izd
print(f"ViT-g: {n_vit:,}  Q-Former: {n_qf:,}  sorgular: {n_sorgu:,} (= 32 x 768)  izdüşüm: {n_izd:,}  "
      f"OPT-2.7B: {n_lm:,}")
esit("izdüşüm parametresi 768*2560 + 2560", n_izd, 768 * tc.hidden_size + tc.hidden_size)
print(f"ikinci aşamada eğitilen (Q-Former + sorgular + izdüşüm): {egitilen:,} = {egitilen / 1e6:.1f}M "
      f"(makale Tablo 2: 107M)")
print(f"toplam: {(n_vit + egitilen + n_lm) / 1e9:.2f}B (makale Tablo 2: 3.8B); eğitilen oranı "
      f"{egitilen / (n_vit + egitilen + n_lm):.4f}")
for ad, n in [("yalnız Q-Former+izdüşüm", egitilen), ("uçtan uca (hepsi)", n_vit + egitilen + n_lm)]:
    print(f"AdamW eğitim durumu, parametre başına 16 bayt: {ad}: {16 * n / 2**30:.1f} GiB")

resim = Image.open(GORUNTU / "fruits.jpg").convert("RGB")
girdi = islemci(images=resim, text="Question: what fruits are in the picture? Answer:", return_tensors="pt")
print(f"pixel_values: {tuple(girdi.pixel_values.shape)}; input_ids: {tuple(girdi.input_ids.shape)}; "
      f"görüntü yer tutucu token sayısı: {int((girdi.input_ids == cfg.image_token_id).sum())}")
esit("yer tutucu sayısı = num_query_tokens", int((girdi.input_ids == cfg.image_token_id).sum()),
     cfg.num_query_tokens)
with torch.no_grad():
    pv = girdi.pixel_values.to(aygit, torch.float16)
    X = model.vision_model(pixel_values=pv).last_hidden_state
    Q = model.query_tokens.expand(1, -1, -1)
    Zq = model.qformer(query_embeds=Q, encoder_hidden_states=X,
                       encoder_attention_mask=torch.ones(X.shape[:2], dtype=torch.long, device=aygit)
                       ).last_hidden_state
    H = model.language_projection(Zq.to(torch.float16))
    hazir = model.get_image_features(pixel_values=pv).pooler_output
yama = (vc.image_size // vc.patch_size) ** 2
print(f"görü çıktısı X: {tuple(X.shape)}  (yama {vc.image_size}/{vc.patch_size} = {vc.image_size // vc.patch_size}; "
      f"{yama} + 1 [CLS] = {yama + 1})")
print(f"sorgular: {tuple(Q.shape)}  Q-Former çıktısı Z: {tuple(Zq.shape)} ({Zq.dtype})  "
      f"izdüşüm H: {tuple(H.shape)} ({H.dtype})")
esit("X şekli", tuple(X.shape), (1, yama + 1, vc.hidden_size))
esit("Z şekli", tuple(Zq.shape), (1, cfg.num_query_tokens, qc.hidden_size))
esit("H şekli", tuple(H.shape), (1, cfg.num_query_tokens, tc.hidden_size))
denetle("elle hesap ile get_image_features farkı", (H.float() - hazir.float()).abs().max().item(), 1e-3)
print(f"sıkıştırma: X {X.shape[1]}x{X.shape[2]} = {X.shape[1] * X.shape[2]:,} sayı; Z 32x768 = {32 * 768:,} sayı; "
      f"oran {X.shape[1] * X.shape[2] / (32 * 768):.2f}")
# Çözünürlükten bağımsızlık: 364 piksel girdi (pos. kodlama ara değerlemeli) -> X büyür, Z aynı kalır
with torch.no_grad():
    pv2 = F.interpolate(pv.float(), size=(364, 364), mode="bilinear", align_corners=False).half()
    X2 = model.vision_model(pixel_values=pv2, interpolate_pos_encoding=True).last_hidden_state
    Z2 = model.qformer(query_embeds=Q, encoder_hidden_states=X2,
                       encoder_attention_mask=torch.ones(X2.shape[:2], dtype=torch.long, device=aygit)
                       ).last_hidden_state
print(f"364x364 girdi: X {tuple(X2.shape)} -> Z {tuple(Z2.shape)} (sorgu sayısı girdiden bağımsız)")


# ---------------------------------------------------------------------------
# 5. Sıfır atışlı altyazı ve görsel soru-cevap
# ---------------------------------------------------------------------------
def uret(resim, istem=None, isin=1, uzunluk_cezasi=1.0, en_cok=30):
    g = islemci(images=resim, text=istem or "", return_tensors="pt")      # boş istem: yalnız 32 yer tutucu + BOS
    g = {k: (v.to(aygit, torch.float16) if v.dtype == torch.float32 else v.to(aygit)) for k, v in g.items()}
    n = g["input_ids"].shape[1]
    with torch.no_grad():
        cikti = model.generate(**g, max_new_tokens=en_cok, num_beams=isin, length_penalty=uzunluk_cezasi,
                               do_sample=False)
    if cikti.shape[1] > n and torch.equal(cikti[0, :n], g["input_ids"][0]):
        cikti = cikti[:, n:]                                       # istemi at, yalnız yeni token'lar
    return islemci.batch_decode(cikti, skip_special_tokens=True)[0].strip()


print("\n=== 5. Sıfır atışlı altyazı (istemsiz, açgözlü) ve VQA (\"Question: {} Answer:\", ışın 5, "
      "uzunluk cezası -1) ===")
kap = cv2.VideoCapture(str(GORUNTU / "vtest.avi"))
kap.set(cv2.CAP_PROP_POS_FRAMES, 300)
ok, kare = kap.read()
kap.release()
video_kare = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
ornekler = [
    ("fruits.jpg", Image.open(GORUNTU / "fruits.jpg").convert("RGB"),
     ["what fruits are in the picture?", "how many apples are there?"]),
    ("messi5.jpg", Image.open(GORUNTU / "messi5.jpg").convert("RGB"),
     ["what sport is being played?", "what color is the player's shirt?"]),
    ("baboon.jpg", Image.open(GORUNTU / "baboon.jpg").convert("RGB"),
     ["what animal is this?", "what color is its nose?"]),
    ("vtest.avi kare 300", video_kare,
     ["where was this picture taken?", "how many people are in the picture?"]),
]
torch.cuda.synchronize()
sure0 = time.time()
sonuclar = []
for ad, res, sorular in ornekler:
    alt = uret(res)
    print(f"[{ad}] {res.size[0]}x{res.size[1]} altyazı: {alt}")
    cevaplar = []
    for s in sorular:
        c = uret(res, f"Question: {s} Answer:", isin=5, uzunluk_cezasi=-1.0, en_cok=10)
        print(f"    S: {s}  C: {c}")
        cevaplar.append((s, c))
    sonuclar.append((ad, res, alt, cevaplar))
torch.cuda.synchronize()
print(f"4 altyazı + 8 soru süresi: {time.time() - sure0:.1f} s")

fig, eksenler = plt.subplots(1, 4, figsize=(15, 5.2))
for ax, (ad, res, alt, cevaplar) in zip(eksenler, sonuclar):
    ax.imshow(res)
    ax.axis("off")
    metin_ = "altyazı: " + alt + "\n" + "\n".join(f"S: {s}\nC: {c}" for s, c in cevaplar)
    ax.set_title(ad, fontsize=10)
    ax.text(0.0, -0.04, "\n".join(textwrap.fill(sat, 38) for sat in metin_.split("\n")),
            transform=ax.transAxes, va="top", fontsize=8)
fig.tight_layout()
fig.subplots_adjust(bottom=0.36)
fig.savefig(CIKTI / "0029_altyazi_vqa.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------------------
# 6. 32 sorgunun bedeli: bağlam maliyeti ve ince ayrıntı
# ---------------------------------------------------------------------------
print("\n=== 6a. Görsel token sayısı ve dil modelindeki bağlam maliyeti (OPT-2.7B, fp16 KV) ===")
M_lm, d_lm = tc.num_hidden_layers, tc.hidden_size
kv_token = 2 * M_lm * d_lm * 2                         # K ve V, her katman, d boyut, 2 bayt
print(f"KV önbellek / token = 2 * M * d * 2 bayt = 2*{M_lm}*{d_lm}*2 = {kv_token:,} bayt = {kv_token / 2**20:.4f} MiB")
for ad, n in [("BLIP-2 sorguları", 32), ("ViT-g yamaları doğrudan (256+1)", yama + 1),
              ("ViT-L/14 336 piksel (24x24)", 576)]:
    print(f"  {ad:34s}: {n:4d} token, KV {n * kv_token / 2**20:7.2f} MiB, ön doldurma ~2N*n = "
          f"{2 * n_lm * n / 1e12:.3f} TFLOP")

print("\n=== 6b. Yazı okuma: aynı sözcük üç boyutta (448x448 tuval, işlemci 224'e küçültür) ===")
okuma = []
for olcek, kalinlik in [(4.0, 10), (1.2, 3), (0.45, 1)]:
    tuval = np.full((448, 448, 3), 255, np.uint8)
    yazi = "MONDAY"
    (gen, yuk), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, olcek, kalinlik)
    if gen > 430:
        olcek = olcek * 430 / gen
        (gen, yuk), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, olcek, kalinlik)
    cv2.putText(tuval, yazi, ((448 - gen) // 2, (448 + yuk) // 2), cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0),
                kalinlik, cv2.LINE_AA)
    res = Image.fromarray(tuval)
    c = uret(res, "Question: what word is written in the image? Answer:", isin=5, uzunluk_cezasi=-1.0, en_cok=10)
    yuk224 = yuk * 224 / 448
    print(f"harf yüksekliği {yuk:3d} px (224'te {yuk224:5.1f} px, yama 14 px): cevap = {c!r}; "
          f"doğru mu: {'MONDAY' in c.upper()}")
    okuma.append((res, yuk, yuk224, c))
fig, eksenler = plt.subplots(1, 3, figsize=(10, 4))
for ax, (res, yuk, yuk224, c) in zip(eksenler, okuma):
    ax.imshow(res)
    ax.axis("off")
    ax.set_title(f"224 pikselde harf ≈ {yuk224:.0f} px\ncevap: {c}", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0029_yazi_okuma.png", dpi=110)
plt.close(fig)

tepe = torch.cuda.max_memory_allocated() / 2**30
print(f"\nTepe GPU belleği (max_memory_allocated): {tepe:.2f} GiB")
denetle("tepe bellek GiB (6'nın altında olmalı)", tepe, 6.0)
print("Grafikler: 0029_maskeler.png, 0029_altyazi_vqa.png, 0029_yazi_okuma.png")
