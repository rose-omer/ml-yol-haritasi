"""Ders 0030 — LLaVA: görsel talimat ince ayarı. Küçük LLaVA tarzı model.

Donmuş SigLIP görü kodlayıcı + eğitilen izdüşüm (doğrusal ya da iki katmanlı MLP)
+ küçük açık dil modeli (Qwen2.5-0.5B-Instruct). Veri: kodda üretilen şekil
görüntüleri ve onların sembolik açıklamaları (altyazı + kutu).

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısı ile):
    asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py ^
        asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0030_kucuk_llava.py
Çıktı: kod/cikti/0030_cikti.txt ve kod/cikti/0030_*.png. Tohum sabit.
"""
import math
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import peft  # noqa: E402
import transformers  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (AutoImageProcessor, AutoModelForCausalLM,  # noqa: E402
                          AutoTokenizer, SiglipVisionModel)

sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
OPENCV = KOK.parents[1] / "asama-4" / "veri" / "opencv"
GORU, DIL = "google/siglip-base-patch16-224", "Qwen/Qwen2.5-0.5B-Instruct"
TOHUM = 0
random.seed(TOHUM)
np.random.seed(TOHUM)
torch.manual_seed(TOHUM)
cihaz = torch.device("cuda")
BAS = time.time()


def baslik(s):
    print(f"\n=== {s} ===", flush=True)


def esik(ad, deger, sinir, buyuk=False):
    """Doğrulamayı eşiğiyle yazar. buyuk=True: değer sınırdan büyük olmalı. Aşılırsa durur."""
    tamam = deger > sinir if buyuk else deger < sinir
    isaret = ">" if buyuk else "<"
    print(f"{ad}: {deger:.4g} (eşik {isaret} {sinir:g}) {'GEÇTİ' if tamam else 'KALDI'}")
    assert tamam, ad


print(f"Python {platform.python_version()}, torch {torch.__version__}, "
      f"transformers {transformers.__version__}, peft {peft.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# ---------------------------------------------------------------------------
baslik("1. Elle örnek: maskeli kayıp, token sayısı, izdüşüm parametresi, POPE ölçüleri")
# Sözlük: 0 red, 1 blue, 2 circle, 3 <stop>. Dizi: [u, v1, v2, q, a1, a2, e].
etiket = torch.tensor([-100, -100, -100, -100, 0, 2, 3])        # yalnız cevap ve durdurma
logit = torch.zeros(7, 4)
logit[3] = torch.tensor([2.0, 0.5, 0.0, -1.0])                    # a1'i tahmin eden konum
logit[4] = torch.tensor([0.0, 0.0, 1.5, 0.5])                     # a2'yi tahmin eden konum
logit[5] = torch.tensor([0.0, -1.0, 0.0, 1.0])                    # e'yi tahmin eden konum
kaydir_logit, kaydir_etiket = logit[:-1], etiket[1:]               # t konumu t+1'i tahmin eder
lp = F.log_softmax(kaydir_logit, dim=-1)
for t in range(6):
    if kaydir_etiket[t] != -100:
        print(f"konum {t} -> hedef {kaydir_etiket[t].item()}: "
              f"p = {lp[t, kaydir_etiket[t]].exp().item():.4f}, -ln p = {-lp[t, kaydir_etiket[t]].item():.4f}")
kayip_el = F.cross_entropy(kaydir_logit, kaydir_etiket, ignore_index=-100)
print(f"maskeli ortalama kayıp = {kayip_el.item():.4f}")

for ad, cozunurluk, yama in [("LLaVA (ViT-L/14, 224)", 224, 14), ("LLaVA-1.5 (ViT-L/14, 336)", 336, 14),
                             ("bu ders (SigLIP B/16, 224)", 224, 16)]:
    print(f"{ad}: ({cozunurluk}/{yama})^2 = {(cozunurluk // yama) ** 2} görsel token")
doseme = (672 // 224) * (448 // 224)
hd = doseme * 256 + 256 + 448 // 14
print(f"LLaVA-1.5-HD 672x448: {doseme} döşeme x 256 + küresel 256 + satır sonu {448 // 14} = {hd}")
for ad, d_v, d_l in [("ViT-L (1024) -> 7B LLM (4096)", 1024, 4096), ("bu ders: SigLIP (768) -> Qwen 0.5B (896)", 768, 896)]:
    dogrusal = d_v * d_l + d_l
    mlp = dogrusal + d_l * d_l + d_l
    print(f"{ad}: doğrusal {dogrusal:,}, iki katmanlı MLP {mlp:,}")
TP, FN, FP, TN = 5, 1, 2, 4
P, R = TP / (TP + FP), TP / (TP + FN)
print(f"POPE elle: doğruluk {(TP + TN) / 12:.4f}, kesinlik {P:.4f}, duyarlık {R:.4f}, "
      f"F1 {2 * P * R / (P + R):.4f}, evet oranı {(TP + FP) / 12:.4f}")

# ---------------------------------------------------------------------------
baslik("2. Sentetik veri: şekiller, sembolik açıklama, üç talimat türü")
RENKLER = {"red": (220, 40, 40), "green": (40, 160, 60), "blue": (40, 80, 220), "yellow": (230, 200, 30)}
SEKILLER = ["circle", "square", "triangle"]
NESNELER = [f"{r} {s}" for r in RENKLER for s in SEKILLER]            # 12 nesne sınıfı
HUCRE = ["top left", "top right", "bottom left", "bottom right"]         # 2x2 ızgara
AGIRLIK = np.array([1.0 / (i + 1) ** 0.6 for i in range(len(NESNELER))])
AGIRLIK /= AGIRLIK.sum()                                                 # popüler nesneler daha sık
ESLER = {"red circle": "blue square", "green triangle": "yellow circle"}  # sık birlikte görülen çiftler


def sahne_uret(rng):
    n = rng.choice([1, 2, 3], p=[0.3, 0.4, 0.3])
    secilen = [NESNELER[rng.choice(len(NESNELER), p=AGIRLIK)]]
    if n >= 2 and secilen[0] in ESLER and rng.random() < 0.7:
        secilen.append(ESLER[secilen[0]])
    while len(secilen) < n:
        aday = NESNELER[rng.choice(len(NESNELER), p=AGIRLIK)]
        if aday not in secilen:
            secilen.append(aday)
    hucreler = rng.permutation(4)[:n]
    nesneler = []
    for ad, h in zip(secilen, hucreler):
        s = int(rng.integers(44, 72))                                    # kenar uzunluğu (piksel)
        pay = 56 - s // 2 - 4
        cx = 56 + 112 * (h % 2) + int(rng.integers(-pay, pay + 1))
        cy = 56 + 112 * (h // 2) + int(rng.integers(-pay, pay + 1))
        kutu = [cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2]
        nesneler.append({"ad": ad, "hucre": int(h), "kutu": kutu})
    nesneler.sort(key=lambda o: o["hucre"])                              # altyazı sırası: okuma sırası
    return nesneler


def ciz(nesneler, rng):
    zemin = int(rng.integers(215, 245))
    img = np.full((224, 224, 3), zemin, np.uint8)
    for o in nesneler:
        renk, sekil = o["ad"].split()
        x1, y1, x2, y2 = o["kutu"]
        c = RENKLER[renk]
        if sekil == "circle":
            cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), (x2 - x1) // 2, c, -1, cv2.LINE_AA)
        elif sekil == "square":
            cv2.rectangle(img, (x1, y1), (x2, y2), c, -1)
        else:
            nokta = np.array([[(x1 + x2) // 2, y1], [x1, y2], [x2, y2]], np.int32)
            cv2.fillPoly(img, [nokta], c, cv2.LINE_AA)
    return img


def altyazi(nesneler):
    adlar = [f"a {o['ad']}" for o in nesneler]
    return adlar[0] + "." if len(adlar) == 1 else ", ".join(adlar[:-1]) + " and " + adlar[-1] + "."


def sembolik(nesneler):
    """GPT-4'e verilen bağlamın karşılığı: altyazı + normalize kutular (görüntünün kendisi yok)."""
    kutular = ", ".join(f"{o['ad']}: [" + ", ".join(f"{v / 224:.3f}" for v in o["kutu"]) + "]" for o in nesneler)
    return f"Caption: {altyazi(nesneler)}\nBoxes: {kutular}"


KISA = " Answer the question using a single word or phrase."
BETIMLE = ["Describe the image briefly.", "Give a short caption for the image.", "What is in the picture?"]


def sembolden_oku(metin):
    """Öğretmen yalnız sembolik metni okur: kutu satırından ad ve konum çıkarır."""
    nesneler = []
    for parca in metin.split("Boxes: ")[1].split("], "):
        ad, kutu = parca.split(": [")
        x1, y1, x2, y2 = [float(v) for v in kutu.strip("]").split(", ")]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        nesneler.append((ad, HUCRE[(cy > 0.5) * 2 + (cx > 0.5)]))
    return nesneler


def ogretmen(metin, rng):
    """GPT-4'ün yerine kurallı öğretmen: sembolik metinden LLaVA'nın üç türünü ve LLaVA-1.5'in kısa VQA türünü üretir."""
    nesneler = sembolden_oku(metin)
    adlar = [a for a, _ in nesneler]
    yok = [a for a in NESNELER if a not in adlar]
    tur = str(rng.choice(["konusma", "ayrinti", "akil", "kisa"], p=[0.35, 0.15, 0.2, 0.3]))
    if tur == "kisa":                                                    # LLaVA-1.5: kısa cevaplı VQA + biçim istemi
        sorular = [(f"Is there a {a} in the image?{KISA}", "Yes") for a in adlar]
        sorular += [(f"Is there a {a} in the image?{KISA}", "No")
                    for a in rng.choice(yok, size=len(adlar), replace=False)]
        secim = rng.permutation(len(sorular))[:4]
        return tur, [sorular[i] for i in secim]
    if tur == "konusma":
        sorular = [(f"How many shapes are there?{KISA}", str(len(adlar)))]
        for a, h in nesneler:
            sorular.append((f"Where is the {a}?", f"The {a} is in the {h}."))
            sorular.append((f"Is there a {a} in the image?{KISA}", "Yes"))
        for a in rng.choice(yok, size=len(adlar), replace=False):
            sorular.append((f"Is there a {a} in the image?{KISA}", "No"))
        secim = rng.permutation(len(sorular))[:3]
        return tur, [sorular[i] for i in secim]
    if tur == "ayrinti":
        cumle = " ".join(f"A {a} is in the {h}." for a, h in nesneler)
        return tur, [("Describe the image in detail.",
                      f"The image shows {len(adlar)} shape{'s' if len(adlar) > 1 else ''} on a gray background. {cumle}")]
    renk = rng.choice(list(RENKLER))
    giden = [a for a in adlar if a.startswith(renk)]
    kalan = [a for a in adlar if not a.startswith(renk)]
    cevap = (f"The image contains {', '.join(adlar)}. The {renk} shapes are "
             f"{', '.join(giden) if giden else 'none'}. Removing them leaves {len(kalan)} shape"
             f"{'' if len(kalan) == 1 else 's'}" + (f": {', '.join(kalan)}." if kalan else "."))
    return "akil", [(f"If all {renk} shapes were removed, what would remain? Explain step by step.", cevap)]


rng = np.random.default_rng(TOHUM)
N_EGT, N_TEST = 3000, 200
sahneler = [sahne_uret(rng) for _ in range(N_EGT + N_TEST)]
goruntuler = [ciz(s, rng) for s in sahneler]
egt, test = list(range(N_EGT)), list(range(N_EGT, N_EGT + N_TEST))
sayim = Counter(o["ad"] for i in egt for o in sahneler[i])
birlikte = Counter()
for i in egt:
    adlar = [o["ad"] for o in sahneler[i]]
    for a in adlar:
        for b in adlar:
            if a != b:
                birlikte[(a, b)] += 1
print(f"eğitim {N_EGT}, test {N_TEST} görüntü; görüntü başına ortalama nesne "
      f"{np.mean([len(s) for s in sahneler]):.2f}")
print("en sık 3 nesne:", sayim.most_common(3))
print("en sık birlikte görülen çift:", birlikte.most_common(1))
print("örnek sembolik bağlam (görüntü 0):\n" + sembolik(sahneler[0]))
for tur_ornek in range(3):
    tur, konusma = ogretmen(sembolik(sahneler[tur_ornek]), np.random.default_rng(10 + tur_ornek))
    print(f"[{tur}] görüntü {tur_ornek} ({altyazi(sahneler[tur_ornek])}) " + " | ".join(f"S: {q} C: {a}" for q, a in konusma))
turler = Counter(str(ogretmen(sembolik(sahneler[i]), np.random.default_rng(i))[0]) for i in egt)
print("talimat türü sayıları:", dict(turler))

fig, eksen = plt.subplots(2, 3, figsize=(9, 6.4))
for k, ax in enumerate(eksen.flat):
    ax.imshow(goruntuler[k])
    ax.set_title(altyazi(sahneler[k]), fontsize=8, wrap=True)
    ax.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0030_ornek_goruntuler.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------------------
baslik("3. Donmuş SigLIP: görsel öznitelik ve şekil denetimi")
islemci = AutoImageProcessor.from_pretrained(GORU)
goru = SiglipVisionModel.from_pretrained(GORU, dtype=torch.float16).to(cihaz).eval()
goru.requires_grad_(False)
KATMAN = -2                                                              # sondan bir önceki katman (LLaVA §5.2)


@torch.no_grad()
def oznitelik(resimler, bs=64):
    parca = []
    for i in range(0, len(resimler), bs):
        px = islemci(images=resimler[i:i + bs], return_tensors="pt")["pixel_values"].to(cihaz, torch.float16)
        if i == 0:
            print("pixel_values:", tuple(px.shape))
        cikis = goru(pixel_values=px, output_hidden_states=True)
        parca.append(cikis.hidden_states[KATMAN].cpu())
    return torch.cat(parca)


Z = oznitelik(goruntuler)
N_V, D_V = Z.shape[1], Z.shape[2]
print("Z_v (tüm görüntüler):", tuple(Z.shape), Z.dtype)
esik("görsel token sayısı farkı |N_v - (224/16)^2|", abs(N_V - (224 // 16) ** 2), 0.5)
Z_bos = oznitelik([np.full((224, 224, 3), 230, np.uint8)])            # boş görüntü (dil önseli denetimi)

# ---------------------------------------------------------------------------
baslik("4. Dil modeli, <image> yer tutucusu, dizi kurma ve kayıp maskesi")
tok = AutoTokenizer.from_pretrained(DIL)
llm = AutoModelForCausalLM.from_pretrained(DIL, dtype=torch.bfloat16).to(cihaz)
llm.requires_grad_(False)
D_L = llm.config.hidden_size
GORSEL = tok.convert_tokens_to_ids("<|image_pad|>")                       # LLaVA'daki <image> yer tutucusu
SON = tok.convert_tokens_to_ids("<|im_end|>")
EVET, HAYIR = tok.convert_tokens_to_ids("Yes"), tok.convert_tokens_to_ids("No")
print(f"LLM gizli boyutu {D_L}, katman {llm.config.num_hidden_layers}, "
      f"yer tutucu id {GORSEL}, durdurma id {SON}, Yes/No id {EVET}/{HAYIR}")
SISTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"


def dizi_kur(konusma, rng=None):
    """Konuşmayı token kimliğine çevirir. Etiket: yalnız asistan cevabı + <|im_end|>; gerisi -100.
    İlk turda görüntü sorudan önce ya da sonra gelir (LLaVA denklem 2)."""
    ids, lab = [], []

    def ekle(metin, ogren):
        parca = tok.encode(metin, add_special_tokens=False)
        ids.extend(parca)
        lab.extend(parca if ogren else [-100] * len(parca))

    ekle(SISTEM, False)
    for t, (soru, cevap) in enumerate(konusma):
        ekle("<|im_start|>user\n", False)
        if t == 0:
            once = rng is None or rng.random() < 0.5
            ekle(("<|image_pad|>\n" + soru) if once else (soru + "\n<|image_pad|>"), False)
        else:
            ekle(soru, False)
        ekle("<|im_end|>\n<|im_start|>assistant\n", False)
        if cevap is None:                                                 # çıkarım: cevap modele kalır
            break
        ekle(cevap + "<|im_end|>", True)
        ekle("\n", False)
    return ids, lab


class Izdusum(nn.Module):
    """LLaVA: H_v = W Z_v (doğrusal). LLaVA-1.5: iki katmanlı MLP, arada GELU."""

    def __init__(self, d_v, d_l, mlp=True):
        super().__init__()
        self.ag = nn.Sequential(nn.Linear(d_v, d_l), nn.GELU(), nn.Linear(d_l, d_l)) if mlp else nn.Linear(d_v, d_l)

    def forward(self, z):
        return self.ag(z)


def birlestir(izd, z, diziler):
    """Yer tutucu token'ı N_v görsel token ile değiştirir; sağdan dolgu yapar.
    Döner: gömme (B, T, D_L), dikkat maskesi (B, T), etiket (B, T)."""
    H_v = izd(z.to(cihaz, torch.float32)).to(torch.bfloat16)            # (B, N_v, D_L)
    tablo = llm.get_input_embeddings()
    gommeler, etiketler = [], []
    for b, (ids, lab) in enumerate(diziler):
        p = ids.index(GORSEL)
        e = tablo(torch.tensor(ids, device=cihaz))
        gommeler.append(torch.cat([e[:p], H_v[b], e[p + 1:]]))
        etiketler.append(torch.tensor(lab[:p] + [-100] * H_v.shape[1] + lab[p + 1:], device=cihaz))
    T = max(len(g) for g in gommeler)
    emb = torch.zeros(len(diziler), T, D_L, device=cihaz, dtype=torch.bfloat16)
    maske = torch.zeros(len(diziler), T, device=cihaz, dtype=torch.long)
    etk = torch.full((len(diziler), T), -100, device=cihaz)
    for b, (g, l) in enumerate(zip(gommeler, etiketler)):
        emb[b, :len(g)], maske[b, :len(g)], etk[b, :len(l)] = g, 1, l
    return emb, maske, etk


def maskeli_kayip(emb, maske, etk):
    """Kaydır, yalnız etiketli konumlarda lm_head uygula, ortalama çapraz entropi."""
    h = llm.model(inputs_embeds=emb, attention_mask=maske).last_hidden_state
    h, hedef = h[:, :-1], etk[:, 1:]
    secim = hedef != -100
    logit = llm.lm_head(h[secim]).float()
    return F.cross_entropy(logit, hedef[secim])


ornek_rng = np.random.default_rng(1)
diziler = [dizi_kur([(BETIMLE[0], altyazi(sahneler[i]))]) for i in (0, 1)]
ids0 = diziler[0][0]
print("örnek dizi (görüntü 0):", repr(tok.decode(ids0)))
print("metin uzunluğu:", len(ids0), " etiketli token:", sum(l != -100 for l in diziler[0][1]),
      " cevap token'ı:", repr(tok.decode([t for t, l in zip(*diziler[0]) if l != -100])))
izd_den = Izdusum(D_V, D_L).to(cihaz)
emb, maske, etk = birlestir(izd_den, Z[[0, 1]], diziler)
print("H_v:", tuple(izd_den(Z[[0]].to(cihaz, torch.float32)).shape), " birleşik gömme:", tuple(emb.shape))
esik("gömme uzunluğu farkı |T - (metin - 1 + N_v)|", abs(int(maske[0].sum()) - (len(ids0) - 1 + N_V)), 0.5)
p0 = ids0.index(GORSEL)
esik("görsel konumlarda etiketli token sayısı", int((etk[0, p0:p0 + N_V] != -100).sum()), 0.5)
with torch.no_grad():
    k1 = maskeli_kayip(emb, maske, etk)
    k2 = llm(inputs_embeds=emb, attention_mask=maske, labels=etk).loss.float()
print(f"kendi maskeli kaybımız {k1.item():.5f}, HF labels kaybı {k2.item():.5f}")
esik("iki kayıp farkı", abs(k1 - k2).item(), 2e-2)

# ---------------------------------------------------------------------------
baslik("5. Birinci aşama: hizalama ön eğitimi (yalnız izdüşüm eğitilir)")


def egit(izd, parametreler, adim, lr, veri_fn, bs, etiket_adi):
    """AdamW + %3 warmup + kosinüs. veri_fn(indeksler, rng) -> dizi listesi."""
    opt = torch.optim.AdamW(parametreler, lr=lr, weight_decay=0.0)
    isinma = max(1, int(0.03 * adim))
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else 0.5 * (1 + math.cos(math.pi * (s - isinma) / (adim - isinma))))
    rng_e = np.random.default_rng(TOHUM + 7)
    gecmis, t0 = [], time.time()
    llm.train()                                                          # LoRA dropout yalnız train kipinde çalışır
    for s in range(adim):
        idx = rng_e.choice(egt, size=bs, replace=False)
        emb, maske, etk = birlestir(izd, Z[torch.as_tensor(idx)], veri_fn(idx, rng_e))
        kayip = maskeli_kayip(emb, maske, etk)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if s == 0:
            llm_grad = sum(p.grad is not None for p in llm.parameters() if not p.requires_grad)
            print(f"[{etiket_adi}] ilk adım: donmuş LLM parametresinde grad olan tensör sayısı = {llm_grad}, "
                  f"izdüşüm grad normu = {torch.norm(torch.stack([p.grad.norm() for p in izd.parameters()])).item():.4f}")
        opt.step()
        plan.step()
        gecmis.append(kayip.item())
        if (s + 1) % (adim // 4) == 0:
            print(f"[{etiket_adi}] adım {s + 1}/{adim}: kayıp (son 25 ort.) {np.mean(gecmis[-25:]):.4f}, "
                  f"{time.time() - t0:.0f} s")
    llm.eval()
    print(f"[{etiket_adi}] eğitim sonu, o ana kadarki tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    return gecmis


def altyazi_verisi(idx, r):
    return [dizi_kur([(BETIMLE[r.integers(len(BETIMLE))], altyazi(sahneler[i]))], r) for i in idx]


@torch.no_grad()
def test_kaybi(izd, veri_fn):
    r = np.random.default_rng(99)
    k = [maskeli_kayip(*birlestir(izd, Z[test[i:i + 25]], veri_fn(test[i:i + 25], r))).item() for i in range(0, N_TEST, 25)]
    return float(np.mean(k))


ADIM1, BS1 = 400, 16
eğri1 = {}
for mlp, lr in [(False, 2e-3), (True, 1e-3)]:                            # LLaVA: 2e-3 doğrusal; LLaVA-1.5: 1e-3 MLP
    torch.manual_seed(TOHUM)
    izd = Izdusum(D_V, D_L, mlp=mlp).to(cihaz)
    ad = "MLP" if mlp else "doğrusal"
    print(f"{ad} izdüşüm parametresi: {sum(p.numel() for p in izd.parameters()):,}")
    with torch.no_grad():
        once = test_kaybi(izd, altyazi_verisi)
    eğri1[ad] = egit(izd, list(izd.parameters()), ADIM1, lr, altyazi_verisi, BS1, ad)
    print(f"[{ad}] test altyazı kaybı: eğitim öncesi {once:.4f} -> sonrası {test_kaybi(izd, altyazi_verisi):.4f}")
    if mlp:
        izd_mlp = izd
    else:
        izd_dog = izd


@torch.no_grad()
def uret(izd, z, konusma, en_cok=60):
    ids, _ = dizi_kur(konusma)
    emb, maske, _ = birlestir(izd, z, [(ids, [-100] * len(ids))])
    cikis = llm.generate(inputs_embeds=emb, attention_mask=maske, max_new_tokens=en_cok, do_sample=False,
                         eos_token_id=SON, pad_token_id=tok.pad_token_id)
    return tok.decode(cikis[0], skip_special_tokens=True).strip()


def nesne_bul(metin):
    m = metin.lower()
    return {a for a in NESNELER if a in m}


ALTN = 50


def altyazi_olc(izd, n=ALTN):
    tam, uydurma, anilan = 0, 0, 0
    for i in test[:n]:
        bulunan = nesne_bul(uret(izd, Z[[i]], [(BETIMLE[0], None)]))
        gercek = {o["ad"] for o in sahneler[i]}
        tam += bulunan == gercek
        uydurma += len(bulunan - gercek)
        anilan += len(bulunan)
    return tam / n, uydurma / max(anilan, 1)


for ad, izd in [("doğrusal", izd_dog), ("MLP", izd_mlp)]:
    tam, uyd = altyazi_olc(izd)
    print(f"[{ad}] {ALTN} test görüntüsü: nesne kümesi tam eşleşme {tam:.2f}, anılan nesnelerde uydurma oranı {uyd:.3f}")
    if ad == "MLP":
        esik("MLP birinci aşama tam eşleşme", tam, 0.5, buyuk=True)
for i in test[:3]:
    print(f"test {i}: gerçek '{altyazi(sahneler[i])}' | model '{uret(izd_mlp, Z[[i]], [(BETIMLE[0], None)])}'")

# ---------------------------------------------------------------------------
baslik("6. POPE tarzı ölçüt: üç negatif örnekleme")


def pope_sorulari(kip, r):
    sorular = []
    populer = [a for a, _ in sayim.most_common()]
    for i in test:
        var = [o["ad"] for o in sahneler[i]]
        yok = [a for a in NESNELER if a not in var]
        if kip == "rastgele":
            neg = list(r.choice(yok, size=len(var), replace=False))
        elif kip == "popüler":
            neg = [a for a in populer if a in yok][:len(var)]
        else:                                                             # çekişmeli: en sık birlikte görülen
            puan = {a: sum(birlikte[(v, a)] for v in var) + 1e-3 * sayim[a] for a in yok}
            neg = sorted(yok, key=lambda a: -puan[a])[:len(var)]
        sorular += [(i, a, 1) for a in var] + [(i, a, 0) for a in neg]
    return sorular


@torch.no_grad()
def pope_olc(izd, sorular, bos=False, bs=32):
    tahmin, top1_disi = [], 0
    for k in range(0, len(sorular), bs):
        parti = sorular[k:k + bs]
        diziler = [dizi_kur([(f"Is there a {a} in the image?{KISA}", None)]) for _, a, _ in parti]
        z = Z_bos.expand(len(parti), -1, -1) if bos else Z[[i for i, _, _ in parti]]
        emb, maske, _ = birlestir(izd, z, [(d, [-100] * len(d)) for d, _ in diziler])
        h = llm.model(inputs_embeds=emb, attention_mask=maske).last_hidden_state
        son = h[torch.arange(len(parti)), maske.sum(1) - 1]
        logit = llm.lm_head(son).float()
        tahmin += (logit[:, EVET] > logit[:, HAYIR]).long().tolist()
        top1_disi += int((~torch.isin(logit.argmax(-1), torch.tensor([EVET, HAYIR], device=cihaz))).sum())
    y = np.array([e for _, _, e in sorular])
    t = np.array(tahmin)
    TP, FP = int(((t == 1) & (y == 1)).sum()), int(((t == 1) & (y == 0)).sum())
    TN, FN = int(((t == 0) & (y == 0)).sum()), int(((t == 0) & (y == 1)).sum())
    P = TP / max(TP + FP, 1)
    R = TP / max(TP + FN, 1)
    return {"doğ": (TP + TN) / len(y), "kes": P, "duy": R, "F1": 2 * P * R / max(P + R, 1e-9),
            "evet": t.mean(), "halüs": FP / max(FP + TN, 1), "top1_disi": top1_disi / len(y)}


r_pope = np.random.default_rng(123)
KIPLER = {k: pope_sorulari(k, r_pope) for k in ["rastgele", "popüler", "çekişmeli"]}
print("soru sayısı (her kip):", {k: len(v) for k, v in KIPLER.items()})
print("çekişmeli örnek, test görüntüsü", test[0], [(a, e) for i, a, e in KIPLER["çekişmeli"] if i == test[0]])
sonuc = {}


def pope_yaz(model_adi, izd, bos=False):
    for kip, sorular in KIPLER.items():
        m = pope_olc(izd, sorular, bos)
        sonuc[(model_adi, kip)] = m
        print(f"{model_adi:24s} {kip:9s} doğ {m['doğ']:.3f} kes {m['kes']:.3f} duy {m['duy']:.3f} "
              f"F1 {m['F1']:.3f} evet {m['evet']:.3f} halüs {m['halüs']:.3f} (Yes/No dışı top-1 {m['top1_disi']:.3f})")


pope_yaz("1. aşama (MLP)", izd_mlp)

# ---------------------------------------------------------------------------
baslik("7. İkinci aşama: uçtan uca talimat ince ayarı (izdüşüm + LoRA)")


def talimat_verisi(idx, r):
    return [dizi_kur(ogretmen(sembolik(sahneler[i]), r)[1], r) for i in idx]


ornek = talimat_verisi([5], np.random.default_rng(3))[0]
print("çok turlu örnek, etiketli kısım:", repr(tok.decode([t for t, l in zip(*ornek) if l != -100])))
llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # 2. aşama: tepe bellek 6 GB altı
llm.enable_input_require_grads()
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
llm_lora = get_peft_model(llm, lora)                                    # LoRA katmanları llm içine yerleşir
egitilen = sum(p.numel() for p in llm.parameters() if p.requires_grad)
print(f"LoRA eğitilen parametre {egitilen:,} / toplam {sum(p.numel() for p in llm.parameters()):,}; "
      f"izdüşüm {sum(p.numel() for p in izd_mlp.parameters()):,}")
izd_mlp.requires_grad_(True)
ADIM2, BS2 = 800, 8
print(f"2. aşama öncesi test talimat kaybı: {test_kaybi(izd_mlp, talimat_verisi):.4f}")

eğri2 = egit(izd_mlp, [{"params": list(izd_mlp.parameters()), "lr": 2e-5},             # izdüşüm: LLaVA'nın 2e-5'i
                      {"params": [p for p in llm.parameters() if p.requires_grad]}],   # LoRA: 2e-4
             ADIM2, 2e-4, talimat_verisi, BS2, "2. aşama")

print(f"2. aşama sonrası test talimat kaybı: {test_kaybi(izd_mlp, talimat_verisi):.4f}")
pope_yaz("2. aşama", izd_mlp)
pope_yaz("2. aşama, boş görüntü", izd_mlp, bos=True)

for i in test[:2]:
    print(f"test {i} ayrıntı: {uret(izd_mlp, Z[[i]], [('Describe the image in detail.', None)])}")
    print(f"test {i} akıl : {uret(izd_mlp, Z[[i]], [('If all red shapes were removed, what would remain? Explain step by step.', None)], 90)}")
meyve = cv2.cvtColor(cv2.resize(cv2.imread(str(OPENCV / "fruits.jpg")), (224, 224)), cv2.COLOR_BGR2RGB)
Z_meyve = oznitelik([meyve])
print(f"dağılım dışı (fruits.jpg) ayrıntı: {uret(izd_mlp, Z_meyve, [('Describe the image in detail.', None)])}")
print(f"toplam süre {time.time() - BAS:.0f} s")

# ---------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
yumusat = lambda x: np.convolve(x, np.ones(20) / 20, mode="valid")  # noqa: E731
for ad, renk in [("doğrusal", "C0"), ("MLP", "C1")]:
    a1.plot(yumusat(eğri1[ad]), color=renk, label=ad)
a1.set_title("1. aşama: altyazı kaybı (yalnız izdüşüm)")
a1.set_xlabel("adım")
a1.set_ylabel("maskeli kayıp")
a1.set_yscale("log")
a1.legend()
a2.plot(yumusat(eğri2), color="C2")
a2.set_title("2. aşama: talimat kaybı (izdüşüm + LoRA)")
a2.set_xlabel("adım")
a2.set_yscale("log")
fig.tight_layout()
fig.savefig(CIKTI / "0030_egitim_kaybi.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
modeller = ["1. aşama (MLP)", "2. aşama", "2. aşama, boş görüntü"]
for j, kip in enumerate(KIPLER):
    ax.bar(np.arange(3) + 0.27 * (j - 1), [sonuc[(m, kip)]["F1"] for m in modeller], 0.27, label=f"F1 {kip}")
ax.plot(np.arange(3), [sonuc[(m, "çekişmeli")]["evet"] for m in modeller], "kD", label="evet oranı (çekişmeli)")
ax.set_xticks(np.arange(3), modeller)
ax.set_ylim(0, 1.3)
ax.axhline(0.5, color="gray", lw=0.8, ls="--")
ax.legend(fontsize=8, loc="upper center", ncol=4)
ax.set_title("POPE tarzı ölçüt: F1 ve evet oranı")
fig.tight_layout()
fig.savefig(CIKTI / "0030_pope.png", dpi=110)
plt.close(fig)
print("PNG: 0030_ornek_goruntuler.png, 0030_egitim_kaybi.png, 0030_pope.png")

baslik("8. Eşikler")
TEPE = torch.cuda.max_memory_allocated()
esik("2. aşama rastgele F1", sonuc[("2. aşama", "rastgele")]["F1"], 0.75, buyuk=True)
esik("2. aşama çekişmeli F1", sonuc[("2. aşama", "çekişmeli")]["F1"], 0.65, buyuk=True)
esik("tepe GPU belleği (GB, bütün çalıştırma)", TEPE / 2**30, 6.0)
esik("1. aşama evet oranı (rastgele)", sonuc[("1. aşama (MLP)", "rastgele")]["evet"], 0.9, buyuk=True)
