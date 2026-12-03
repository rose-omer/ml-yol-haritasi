"""Ders 0015 — LLM nicemleme: RTN, GPTQ, AWQ, LLM.int8() ve GGUF blok biçimleri.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0015_nicemleme.py > asama-7\\kod\\cikti\\0015_cikti.txt
Nicemleme çekirdeği NumPy float64; GPU yalnız Ders 0008 GPT'sinin ileri geçişi (kalibrasyon, doğrulama) ve bir matris-vektör ölçümü için.
Nicemleme "sahte" (fake-quant): ağırlık nicemlenir, geri açılır (dequantize) ve fp32 olarak yerine yazılır; gerçek 4-bit çekirdek yoktur.
Tek GPU, tohum sabit, 10 dakikadan kısa. Çıktı: cikti/0015_cikti.txt, 0015_*.png, 0015_deneme.gguf.
"""
import math
import platform
import struct
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
sys.path.insert(0, str(KOD))
gpt8 = import_module("0008_gpt")                   # Ders 0008 GPT'si (içinde 0007 ve 0002 var)
CIKTI = gpt8.CIKTI
AYGIT = gpt8.AYGIT
T_BAG = gpt8.T_BAGLAM
baslik = gpt8.baslik
TOHUM = 15


def dogru(ad, kosul, ayrinti=""):
    print(f"{ad}{': ' + ayrinti if ayrinti else ''} {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ nicemleme temelleri
def afin_param(w, bit):
    """Son eksen boyunca min-maks afin parametreleri: s = (max-min)/(2^N-1), z = round(-min/s). r = s (q - z)."""
    lo, hi = w.min(-1, keepdims=True), w.max(-1, keepdims=True)
    s = (hi - lo) / (2 ** bit - 1)
    s = np.where(s == 0, 1.0, s)
    z = np.round(-lo / s)
    return s, z


def afin_nicemle(w, s, z, bit):
    """q = clip(round(w/s) + z, 0, 2^N-1); geri açılmış deger s (q - z). Döner: (q, w_hat)."""
    q = np.clip(np.round(w / s) + z, 0, 2 ** bit - 1)
    return q, s * (q - z)


def simetrik_nicemle(w, bit):
    """Simetrik: z = 0, s = absmax / (2^(N-1) - 1), q in [-(2^(N-1)-1), 2^(N-1)-1]."""
    ust = 2 ** (bit - 1) - 1
    s = np.abs(w).max(-1, keepdims=True) / ust
    s = np.where(s == 0, 1.0, s)
    q = np.clip(np.round(w / s), -ust, ust)
    return q, s * q


def rtn(W, bit, grup=-1, simetrik=False):
    """Yuvarlamaya en yakın nicemleme. W (çıkış, girdi); grup girdi ekseninde; grup <= 0: satır başına tek ölçek."""
    d_out, d_in = W.shape
    g = d_in if grup <= 0 else grup
    assert d_in % g == 0
    Wg = W.reshape(d_out, d_in // g, g)
    if simetrik:
        _, Wh = simetrik_nicemle(Wg, bit)
    else:
        s, z = afin_param(Wg, bit)
        _, Wh = afin_nicemle(Wg, s, z, bit)
    return Wh.reshape(d_out, d_in)


def katman_hatasi(W, Wh, A):
    """GPTQ denk. (1): ||W X - W_hat X||_2^2, burada X = A^T (A: n x girdi). Bağıl hata da döner."""
    fark = (W - Wh) @ A.T
    ref = W @ A.T
    return float((fark ** 2).sum()), float((fark ** 2).sum() / (ref ** 2).sum())


# ================================================================ GPTQ
def hessian(A):
    """H = 2 X X^T = 2 A^T A (girdi x girdi)."""
    return 2.0 * A.T @ A


def sogutma(H, oran=0.01):
    """Ölü sütunlar ve sönümleme (damping): H_jj = 0 ise 1; köşegene ortalama köşegenin %1'i eklenir."""
    H = H.copy()
    olu = np.diag(H) == 0
    H[olu, olu] = 1.0
    H += oran * np.mean(np.diag(H)) * np.eye(H.shape[0])
    return H, olu


def gptq(W, H, bit, grup=-1, blok=128, oran=0.01, sira=None, ayrinti=None):
    """GPTQ Algoritma 1 (2210.17323): Cholesky(H^-1)^T, blok blok sütun sütun nicemle, hatayı sağdakilere yay.
    Izgara: grup <= 0 ise başta satır başına tek (min-maks); grup > 0 ise her grubun ilk sütununda,
    o ana dek güncellenmiş ağırlıklardan bulunur (referans uygulama davranışı)."""
    W = W.astype(np.float64).copy()
    d_out, d_in = W.shape
    if sira is not None:
        W, H = W[:, sira], H[np.ix_(sira, sira)]
    Hd, olu = sogutma(H, oran)
    W[:, olu] = 0.0
    Hinv = np.linalg.inv(Hd)
    U = np.linalg.cholesky(Hinv).T                      # üst üçgen; U^T U = H^-1
    Q = np.zeros_like(W)
    if grup <= 0:
        s, z = afin_param(W, bit)
    else:
        assert blok % grup == 0 and d_in % blok == 0
    for i1 in range(0, d_in, blok):
        i2 = min(i1 + blok, d_in)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if grup > 0 and i % grup == 0:
                s, z = afin_param(W1[:, i:i + grup], bit)
            w = W1[:, i]
            q = afin_nicemle(w[:, None], s, z, bit)[1][:, 0]
            Q[:, i1 + i] = q
            hata = (w - q) / U1[i, i]
            W1[:, i:] -= hata[:, None] * U1[i, i:][None, :]
            E1[:, i] = hata
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
        if ayrinti is not None:
            ayrinti.append(float((E1 ** 2).sum()))
    if sira is not None:
        Qgeri = np.zeros_like(Q)
        Qgeri[:, sira] = Q
        Q = Qgeri
    return Q


def obq_saf(W, H, bit, oran=0.0):
    """Aynı sütun sırasında OBQ: denk. (2) ile güncelle, denk. (3) ile ters Hessian'dan satır/sütun at (Cholesky yok).
    Izgara satır başına, başta sabit. gptq(grup=-1, blok=d_in) ile aynı sonucu vermeli."""
    W = W.astype(np.float64).copy()
    d_out, d_in = W.shape
    Hd, olu = sogutma(H, oran)
    W[:, olu] = 0.0
    s, z = afin_param(W, bit)
    Hi = np.linalg.inv(Hd)
    Q = np.zeros_like(W)
    for j in range(d_in):
        # kalan indeksler j..d_in-1; Hi şu an yalnız onların tersi (j. satır/sütun başta)
        w = W[:, j]
        q = afin_nicemle(w[:, None], s, z, bit)[1][:, 0]
        Q[:, j] = q
        delta = -((w - q) / Hi[0, 0])[:, None] * Hi[0:1, :]          # denk. (2): tüm kalan ağırlıklar
        W[:, j:] += delta
        Hi = (Hi - np.outer(Hi[:, 0], Hi[0, :]) / Hi[0, 0])[1:, 1:]  # denk. (3)
    return Q


# ================================================================ AWQ
def awq_ara(W, A, bit, grup, n_izgara=21, n_tok=2048):
    """Denk. (5): s = sX^alpha, alpha in [0,1] ızgara araması; L(s) = ||Q(W diag(s)) diag(s)^-1 X - W X||.
    sX: kanal başına ortalama |aktivasyon|. s, referans uygulamadaki gibi sqrt(max*min) ile normlanır."""
    A = A[:n_tok]
    sx = np.maximum(np.abs(A).mean(0), 1e-8)
    ref = A @ W.T
    en_iyi = (1e300, 0.0, np.ones(W.shape[1]))
    egri = []
    for a in np.linspace(0.0, 1.0, n_izgara):
        s = sx ** a
        s = s / math.sqrt(s.max() * s.min())
        Wh = rtn(W * s[None, :], bit, grup) / s[None, :]
        hata = float(((A @ Wh.T - ref) ** 2).mean())
        egri.append((a, hata))
        if hata < en_iyi[0]:
            en_iyi = (hata, a, s)
    return en_iyi[1], en_iyi[2], rtn(W * en_iyi[2][None, :], bit, grup) / en_iyi[2][None, :], egri


# ================================================================ LLM.int8()
def int8_vektorel(X, W):
    """Satır başına (X) ve sütun başına (W) absmax; C = X_i8 W_i8 * (Cx ⊗ Cw) / 127^2 (2208.07339 Bölüm 2.1)."""
    Cx = np.abs(X).max(1, keepdims=True)
    Cw = np.abs(W).max(0, keepdims=True)
    Xi = np.round(127 * X / Cx)
    Wi = np.round(127 * W / Cw)
    return (Xi @ Wi) * (Cx * Cw) / 127 ** 2


def int8_ayristirma(X, W, esik=6.0):
    """Denk. (8): |x| > esik içeren özellik boyutları O fp'de, kalan 8-bit. Döner (C, |O|)."""
    O = np.abs(X).max(0) > esik
    C = X[:, O] @ W[O, :]
    if (~O).any():
        C = C + int8_vektorel(X[:, ~O], W[~O, :])
    return C, int(O.sum())


# ================================================================ GGUF blok biçimleri (llama.cpp düzeni, NumPy)
def fp16(x):
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def q8_0(w):
    """32'lik blok: fp16 d = absmax/127, 32 x int8. 34 bayt/32 ağırlık. Döner (geri açılmış, bayt dizisi)."""
    b = w.reshape(-1, 32)
    d = fp16(np.abs(b).max(1, keepdims=True) / 127)
    dd = np.where(d == 0, 1.0, d)
    q = np.clip(np.round(b / dd), -127, 127)
    ham = np.concatenate([d.astype(np.float16).view(np.uint8).reshape(-1, 2), q.astype(np.int8).view(np.uint8)], axis=1)
    return (d * q).reshape(w.shape), ham


def q4_0(w):
    """32'lik blok: fp16 d = (işaretli en büyük |w|)/-8, q = clip(trunc(w/d + 8,5), 0, 15). 18 bayt/32."""
    b = w.reshape(-1, 32)
    imax = np.abs(b).argmax(1)
    mx = b[np.arange(len(b)), imax][:, None]
    d = fp16(mx / -8)
    dd = np.where(d == 0, 1.0, d)
    q = np.clip(np.floor(b / dd + 8.5), 0, 15)
    return (d * (q - 8)).reshape(w.shape)


def q4_k(w):
    """Süper blok 256 = 8 alt blok x 32. Alt blok: w ~ d sc_j q - dmin m_j; sc_j ve m_j 6-bit; d, dmin fp16.
    Bayt: 128 (4-bit q) + 12 (8 sc + 8 m, 6'şar bit) + 2 + 2 = 144 / 256 = 4,5 bit/ağırlık. Bit düzeni birebir değil, matematik aynı."""
    b = w.reshape(-1, 8, 32)
    lo = np.minimum(b.min(2), 0.0)                       # alt blok minimumu, en çok 0 (m_j >= 0)
    hi = b.max(2)
    sc = (hi - lo) / 15.0                                 # alt blok ölçeği
    m = -lo                                               # alt blok kayması (>= 0)
    d = fp16(sc.max(1, keepdims=True) / 63)
    dmin = fp16(m.max(1, keepdims=True) / 63)
    dd = np.where(d == 0, 1.0, d)
    dmm = np.where(dmin == 0, 1.0, dmin)
    scq = np.clip(np.round(sc / dd), 0, 63)
    mq = np.clip(np.round(m / dmm), 0, 63)
    olcek = d * scq
    olcek_g = np.where(olcek == 0, 1.0, olcek)[..., None]
    q = np.clip(np.round((b + (dmin * mq)[..., None]) / olcek_g), 0, 15)
    return (olcek[..., None] * q - (dmin * mq)[..., None]).reshape(w.shape)


def q6_k(w):
    """Süper blok 256 = 16 alt blok x 16. Simetrik: w ~ d sc_j (q - 32), q 6-bit, sc_j int8, d fp16.
    Bayt: 192 + 16 + 2 = 210 / 256 = 6,5625 bit/ağırlık."""
    b = w.reshape(-1, 16, 16)
    imax = np.abs(b).argmax(2)
    mx = np.take_along_axis(b, imax[..., None], 2)[..., 0]
    sc = mx / -32.0
    d = fp16(np.abs(sc).max(1, keepdims=True) / 127)
    dd = np.where(d == 0, 1.0, d)
    scq = np.clip(np.round(sc / dd), -128, 127)
    olcek = d * scq
    olcek_g = np.where(olcek == 0, 1.0, olcek)[..., None]
    q = np.clip(np.round(b / olcek_g) + 32, 0, 63)
    return (olcek[..., None] * (q - 32)).reshape(w.shape)


BLOK_BAYT = {"F16": (1, 2), "Q8_0": (32, 34), "Q4_0": (32, 18), "Q4_K": (256, 144), "Q6_K": (256, 210)}
GGML_TUR = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "Q4_K": 12, "Q6_K": 14}


def gguf_yaz(yol, ust_veri, tensorlar, hiza=32):
    """GGUF v3: magic 'GGUF', surum u32, tensor sayisi u64, ust veri sayisi u64; ust veri; tensor bilgileri; hizalı veri.
    ust_veri: [(anahtar, tur_kodu, deger)]; tur 4 = UINT32, 6 = FLOAT32, 8 = STRING.
    tensorlar: [(ad, boyutlar (içten dışa: ne[0] en hızlı), tür_adı, bayt)]."""
    def dize(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    f = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensorlar)) + struct.pack("<Q", len(ust_veri) + 1))
    f += dize("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", hiza)
    for ad, tur, deger in ust_veri:
        f += dize(ad) + struct.pack("<I", tur)
        f += struct.pack("<I", deger) if tur == 4 else struct.pack("<f", deger) if tur == 6 else dize(deger)
    ofset, bilgi = 0, bytearray()
    for ad, boy, tur, bayt in tensorlar:
        bilgi += dize(ad) + struct.pack("<I", len(boy)) + b"".join(struct.pack("<Q", x) for x in boy)
        bilgi += struct.pack("<I", GGML_TUR[tur]) + struct.pack("<Q", ofset)
        ofset += (len(bayt) + hiza - 1) // hiza * hiza
    f += bilgi
    f += b"\0" * ((-len(f)) % hiza)
    for ad, boy, tur, bayt in tensorlar:
        f += bytes(bayt) + b"\0" * ((-len(bayt)) % hiza)
    Path(yol).write_bytes(bytes(f))
    return len(f)


def gguf_oku(yol):
    """Başlığı, üst veriyi ve tensor bilgilerini okur; veri bölgesinin başlangıç ofsetini döndürür."""
    b = Path(yol).read_bytes()
    p = 0

    def al(fmt):
        nonlocal p
        v = struct.unpack_from(fmt, b, p)
        p += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def dize():
        nonlocal p
        n = al("<Q")
        s = b[p:p + n].decode("utf-8")
        p += n
        return s

    assert b[:4] == b"GGUF"
    p = 4
    surum, n_t, n_kv = al("<I"), al("<Q"), al("<Q")
    kv = {}
    for _ in range(n_kv):
        ad, tur = dize(), al("<I")
        kv[ad] = al("<I") if tur == 4 else al("<f") if tur == 6 else dize()
    tens = []
    for _ in range(n_t):
        ad, nd = dize(), al("<I")
        boy = [al("<Q") for _ in range(nd)]
        tur, ofs = al("<I"), al("<Q")
        tens.append((ad, boy, tur, ofs))
    hiza = kv["general.alignment"]
    veri0 = p + (-p) % hiza
    return b, surum, kv, tens, veri0


# ================================================================ veri ve model yardımcıları
def sentetik_aktivasyon(n, d, gen, aykiri=(), r=32, sapma=0.8):
    """Gerçek aktivasyona benzer: düşük sıralı ortak yapı + gürültü, kanal başına lognormal ölçek, birkaç aykırı kanal."""
    Z = gen.standard_normal((n, r))
    M = gen.standard_normal((r, d)) / math.sqrt(r)
    X = Z @ M + 0.3 * gen.standard_normal((n, d))
    X *= np.exp(sapma * gen.standard_normal(d))[None, :]
    for c, k in aykiri:
        X[:, c] *= k
    return X


@torch.no_grad()
def dogr_kayip(model, dogr, B=64):
    """fp32 doğrulama kaybı, Ders 0008 ile aynı pencereler (örtüşmesiz T=256), bf16 autocast YOK."""
    model.eval()
    n = (len(dogr) - 1) // T_BAG
    top, say = 0.0, 0
    for b0 in range(0, n, B):
        j = range(b0 * T_BAG, min(b0 + B, n) * T_BAG, T_BAG)
        x = torch.stack([torch.from_numpy(dogr[i:i + T_BAG].astype(np.int64)) for i in j]).to(AYGIT)
        y = torch.stack([torch.from_numpy(dogr[i + 1:i + T_BAG + 1].astype(np.int64)) for i in j]).to(AYGIT)
        _, kayip = model(x, y)
        top += kayip.item() * y.numel()
        say += y.numel()
    return top / say


def dogrusal_listesi(blok):
    """(ad, modül) beş doğrusal katman; W1 ve W3 aynı girdiyi (norm2 çıkışı) okur."""
    return [("W_qkv", blok.attn.W_qkv), ("W_o", blok.attn.W_o), ("W1", blok.ffn.W1), ("W3", blok.ffn.W3), ("W2", blok.ffn.W2)]


@torch.no_grad()
def kalibrasyon(model, egitim, n_pencere=128, tohum=TOHUM, kayit=("W_qkv", "W_o", "W1", "W3", "W2"), blok_idx=None,
                tut=4096):
    """128 pencere x 256 token. Kancalarla her doğrusal katmanın girdisini toplar:
    H = 2 A^T A (float64), kanal başına absmax, rastgele `tut` token'lık A altkümesi. Döner: {(blok, ad): sözlük}."""
    gen = torch.Generator().manual_seed(tohum)
    j = torch.randint(0, len(egitim) - T_BAG, (n_pencere,), generator=gen).tolist()
    x = torch.stack([torch.from_numpy(egitim[i:i + T_BAG].astype(np.int64)) for i in j]).to(AYGIT)
    bloklar = range(len(model.bloklar)) if blok_idx is None else [blok_idx]
    sonuc, kancalar = {}, []
    for bi in bloklar:
        for ad, mod in dogrusal_listesi(model.bloklar[bi]):
            if ad not in kayit or (ad == "W3"):
                continue
            d_in = mod.in_features
            sonuc[(bi, ad)] = dict(H=torch.zeros(d_in, d_in, dtype=torch.float64, device=AYGIT),
                                   mx=torch.zeros(d_in, device=AYGIT), A=[], n=0)

            def kanca(m, girdi, cikti, anahtar=(bi, ad)):
                a = girdi[0].reshape(-1, girdi[0].shape[-1])
                s = sonuc[anahtar]
                s["H"] += 2.0 * (a.double().T @ a.double())
                s["mx"] = torch.maximum(s["mx"], a.abs().max(0).values)
                s["A"].append(a[torch.randperm(a.shape[0], generator=gen.manual_seed(tohum + s["n"]))[:tut // 8].to(AYGIT)].float().cpu())
                s["n"] += 1
            kancalar.append(mod.register_forward_hook(kanca))
    for b0 in range(0, n_pencere, 16):
        model(x[b0:b0 + 16])
    for k in kancalar:
        k.remove()
    for s in sonuc.values():
        s["H"] = s["H"].cpu().numpy()
        s["mx"] = s["mx"].cpu().numpy()
        s["A"] = torch.cat(s["A"]).numpy().astype(np.float64)
    return sonuc


@torch.no_grad()
def modeli_nicemle(model_yukle, egitim, yontem, bit, grup):
    """Her blokta beş doğrusal katmanı nicemler. Gömme/çıkış başı (bağlı) ve normlar fp32 kalır.
    yontem: 'rtn' | 'gptq' | 'awq'. GPTQ ardışıktır: blok b, nicemlenmiş 0..b-1 bloklarının çıktısıyla kalibre edilir."""
    model = model_yukle()
    for bi, blok in enumerate(model.bloklar):
        if yontem == "rtn":
            for ad, mod in dogrusal_listesi(blok):
                W = mod.weight.detach().double().cpu().numpy()
                mod.weight.copy_(torch.from_numpy(rtn(W, bit, grup)).float().to(AYGIT))
            continue
        kal = kalibrasyon(model, egitim, blok_idx=bi)
        W1m, W3m = blok.ffn.W1, blok.ffn.W3
        if yontem == "gptq":
            for ad, mod in dogrusal_listesi(blok):
                anahtar = (bi, "W1") if ad == "W3" else (bi, ad)
                W = mod.weight.detach().double().cpu().numpy()
                Q = gptq(W, kal[anahtar]["H"], bit, grup)
                mod.weight.copy_(torch.from_numpy(Q).float().to(AYGIT))
        else:   # awq: W1 ve W3 aynı girdiyi paylaşır, ortak s aranır (norm2'ye eritilebilsin)
            for ad in ("W_qkv", "W_o", "W2"):
                mod = dict(dogrusal_listesi(blok))[ad]
                W = mod.weight.detach().double().cpu().numpy()
                _, _, Wh, _ = awq_ara(W, kal[(bi, ad)]["A"], bit, grup)
                mod.weight.copy_(torch.from_numpy(Wh).float().to(AYGIT))
            Wcat = np.concatenate([W1m.weight.detach().double().cpu().numpy(), W3m.weight.detach().double().cpu().numpy()], 0)
            _, _, Wh, _ = awq_ara(Wcat, kal[(bi, "W1")]["A"], bit, grup)
            h = W1m.weight.shape[0]
            W1m.weight.copy_(torch.from_numpy(Wh[:h]).float().to(AYGIT))
            W3m.weight.copy_(torch.from_numpy(Wh[h:]).float().to(AYGIT))
    return model


# ================================================================ bölümler
def bolum_elle():
    baslik("2. Elle örnek: afin ve simetrik nicemleme, grup başına ölçek (8 ağırlık, 4-bit)")
    w = np.array([0.12, -0.05, 0.31, -0.22, 0.04, 0.18, -0.30, 0.09])
    s, z = afin_param(w, 4)
    s, z = float(s[0]), float(z[0])
    q, wh = afin_nicemle(w, s, z, 4)
    print(f"w          = {np.round(w, 4).tolist()}")
    print(f"min {w.min():.2f}  maks {w.max():.2f}  s = (maks-min)/15 = {s:.6f}  z = round(-min/s) = round({-w.min() / s:.4f}) = {int(z)}")
    print(f"w/s        = {np.round(w / s, 3).tolist()}")
    print(f"q          = {q.astype(int).tolist()}   (q = clip(round(w/s)+z, 0, 15))")
    print(f"w_hat=s(q-z)= {np.round(wh, 4).tolist()}")
    print(f"hata       = {np.round(wh - w, 4).tolist()}   |hata| en çok {np.abs(wh - w).max():.5f} <= s/2 = {float(s) / 2:.5f}")
    qs, whs = simetrik_nicemle(w, 4)
    ss = np.abs(w).max() / 7
    print(f"simetrik: s = absmax/7 = {ss:.6f}; q = {qs.astype(int).tolist()}; |hata| en çok {np.abs(whs - w).max():.5f} (<= s/2 = {ss / 2:.5f})")
    dogru("afin: |hata| <= s/2", np.abs(wh - w).max() <= float(s) / 2 + 1e-12)
    # aynı 8 ağırlığa 1 aykırı: grup 8 ile grup 4
    w2 = np.concatenate([w, [1.50, -0.02, 0.07, 0.15, -0.11, 0.06, 0.02, -0.09]])
    for g in (16, 8, 4):
        wh2 = rtn(w2[None, :], 4, g)[0]
        print(f"16 ağırlık (biri 1,50), grup {g:2d}: MSE = {np.mean((wh2 - w2) ** 2):.3e}")


def bolum_bellek():
    baslik("3. Bellek hesabı: parametre x bit / 8 ve decode üst sınırı")
    N = 7.0e9
    bw = 646e9            # Ders 0013 ölçümü: kopyalama 646 GB/s (RTX 5070 Ti)
    print(f"N = 7,0e9 parametre; bant genişliği 646 GB/s (Ders 0013 ölçümü)")
    print(f"{'biçim':28s} {'bit/ağırlık':>11s} {'GB':>8s} {'üst sınır token/s':>18s}")
    satir = [("fp16", 16.0), ("int8 (satır başına ölçek)", 8.0), ("4-bit, satır başına ölçek", 4.0),
             ("4-bit g128 (fp16 s + 4-bit z)", 4 + (16 + 4) / 128), ("4-bit g128 (yalnız fp16 s)", 4 + 16 / 128),
             ("4-bit g32 (fp16 s + 4-bit z)", 4 + (16 + 4) / 32)]
    for ad, b in satir:
        gb = N * b / 8 / 1e9
        print(f"{ad:28s} {b:11.3f} {gb:8.2f} {bw / (gb * 1e9):18.1f}")
    # kaba ölçüm: fp16 matris-vektör
    if AYGIT == "cuda":
        W = torch.randn(8192, 8192, device=AYGIT, dtype=torch.float16)
        x = torch.randn(8192, 1, device=AYGIT, dtype=torch.float16)
        for _ in range(5):
            W @ x
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            W @ x
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) / 50
        print(f"ölçüm: fp16 W(8192x8192) @ x: {t * 1e6:.0f} µs; okunan {W.numel() * 2 / 2**20:.0f} MiB -> {W.numel() * 2 / t / 1e9:.0f} GB/s")
        print("int4 çekirdeği bu derste ölçülmedi: üst sınır yalnız bayt sayımıdır (süre ~ bayt / bant genişliği).")
        del W, x
    return satir


def bolum_grup(gen):
    baslik("4. RTN: grup boyutu, 4-bit, N(0, 1) ağırlık + aykırılar (sentetik)")
    d_out, d_in = 512, 1024
    W = gen.standard_normal((d_out, d_in))
    idx = gen.choice(d_in, 8, replace=False)
    W[:, idx] *= 8          # 8 sütun 8 kat büyük
    print(f"W {d_out}x{d_in}; 8 sütun 8 kat geniş (aykırı kanal)")
    print(f"{'grup':>8s} {'MSE':>12s} {'bit/ağırlık (fp16 s+4b z)':>26s}")
    sonuc = []
    for g in (-1, 256, 128, 64, 32, 16):
        Wh = rtn(W, 4, g)
        mse = np.mean((W - Wh) ** 2)
        bpw = 4 + (16 + 4) / (d_in if g <= 0 else g)
        sonuc.append((g, mse, bpw))
        print(f"{('satır' if g <= 0 else g):>8} {mse:12.5f} {bpw:26.3f}")
    # simetrik karşılaştırma
    print(f"simetrik g128 MSE = {np.mean((W - rtn(W, 4, 128, simetrik=True)) ** 2):.5f}  (afin g128 {np.mean((W - rtn(W, 4, 128)) ** 2):.5f})")
    dogru("küçük grup MSE'yi düşürür (g16 < g128 < satır)", sonuc[-1][1] < sonuc[2][1] < sonuc[0][1])
    return sonuc


def bolum_aykiri(model, egitim):
    baslik("5. Aykırı kanallar: gerçek GPT girdileri ve LLM.int8() ayrıştırması")
    kal = kalibrasyon(model, egitim)
    print("kanal başına |a| en büyüğü (128 pencere x 256 token), her doğrusal katmanın girdisi")
    print(f"{'blok':>4s} {'katman':>6s} {'en büyük':>9s} {'ortanca kanal':>14s} {'oran':>7s} {'|a|>6 kanal':>12s}")
    ozet = []
    for (bi, ad), s in sorted(kal.items()):
        mx = s["mx"]
        ozet.append((bi, ad, mx.max(), float(np.median(mx)), int((mx > 6.0).sum()), mx.size))
        print(f"{bi:4d} {ad:>6s} {mx.max():9.2f} {np.median(mx):14.2f} {mx.max() / np.median(mx):7.1f} {int((mx > 6.0).sum()):7d}/{mx.size}")
    # sentetik: aykırı kanallı X ile LLM.int8()
    gen = np.random.default_rng(TOHUM)
    X = gen.standard_normal((256, 256))
    X[:, [17, 101]] *= 40
    W = gen.standard_normal((256, 128)) * 0.05
    ref = X @ W
    C8 = int8_vektorel(X, W)
    Cd, nO = int8_ayristirma(X, W, 6.0)
    ha = lambda C: float(np.linalg.norm(C - ref) / np.linalg.norm(ref))   # noqa: E731
    print(f"sentetik X 256x256, 2 kanal x40: |O| = {nO}; bağıl hata: vektörel int8 {ha(C8):.5f}, ayrıştırmalı {ha(Cd):.5f}")
    X0 = gen.standard_normal((256, 256))
    print(f"aykırısız X: vektörel int8 bağıl hata {float(np.linalg.norm(int8_vektorel(X0, W) - X0 @ W) / np.linalg.norm(X0 @ W)):.5f}")
    dogru("ayrıştırma aykırılı girdide hatayı düşürür", ha(Cd) < ha(C8))
    return kal, ozet, (ha(C8), ha(Cd))


def bolum_gptq_elle():
    baslik("6. GPTQ elle örnek: 1 satır, 3 ağırlık, ızgara adımı 0,5, H = 2XX^T")
    H = np.array([[4.0, 2, 0], [2, 4, 2], [0, 2, 4]])
    bul = None
    for w in ([0.7, 0.3, 0.3], [0.8, -0.3, 0.1], [0.6, 0.2, -0.3], [0.7, -0.2, 0.2], [0.76, 0.2, 0.28]):
        w = np.array(w)
        q = lambda x: np.round(x / 0.5) * 0.5   # noqa: E731
        Hi = np.linalg.inv(H)
        U = np.linalg.cholesky(Hi).T
        ww, Q, E = w.copy(), np.zeros(3), np.zeros(3)
        for j in range(3):
            Q[j] = q(ww[j])
            E[j] = (ww[j] - Q[j]) / U[j, j]
            ww[j:] -= E[j] * U[j, j:]
        rtn_h = (w - q(w)) @ H @ (w - q(w)) / 2
        gp_h = (w - Q) @ H @ (w - Q) / 2
        if gp_h < rtn_h - 0.01:
            bul = w
            break
    w = bul
    print(f"W = {w.tolist()}; ızgara: q(x) = 0,5 round(2x); H =\n{H}")
    Hi = np.linalg.inv(H)
    print(f"H^-1 = (1/32) [[12,-8,4],[-8,16,-8],[4,-8,12]] =\n{np.round(Hi, 6)}")
    U = np.linalg.cholesky(Hi).T
    print(f"Cholesky(H^-1)^T = U =\n{np.round(U, 6)}")
    print(f"U^T U - H^-1 en büyük fark: {np.abs(U.T @ U - Hi).max():.2e}")
    # saf OBQ yolu (denk. 2 ve 3)
    ww, Hf = w.copy(), Hi.copy()
    print("--- OBQ yolu (denk. 2, 3) ---")
    for j in range(3):
        q = np.round(ww[j] / 0.5) * 0.5
        hata = (ww[j] - q) / Hf[0, 0]
        print(f"adım {j + 1}: w_{j + 1} = {ww[j]:.6f} -> q = {q:.1f}; [H^-1_F]_qq = {Hf[0, 0]:.6f}; hata/[H^-1]qq = {hata:.6f}")
        ww[j] = q
        ww[j + 1:] -= hata * Hf[0, 1:]
        print(f"        güncellenen kalan ağırlıklar = {np.round(ww[j + 1:], 6).tolist()}")
        Hf = (Hf - np.outer(Hf[:, 0], Hf[0, :]) / Hf[0, 0])[1:, 1:]
        if len(Hf):
            print(f"        yeni H^-1_F =\n{np.round(Hf, 6)}")
    qobq = ww
    # Cholesky yolu
    ww = w.copy()
    qch = np.zeros(3)
    print("--- Cholesky yolu (Algoritma 1) ---")
    for j in range(3):
        qch[j] = np.round(ww[j] / 0.5) * 0.5
        e = (ww[j] - qch[j]) / U[j, j]
        ww[j:] -= e * U[j, j:]
        print(f"adım {j + 1}: U_jj = {U[j, j]:.6f}; E_j = (w-q)/U_jj = {e:.6f}; q = {qch[j]:.1f}")
    q_rtn = np.round(w / 0.5) * 0.5
    print(f"RTN : {q_rtn.tolist()}  hata^T H hata / 2 (= ||(W-What)X||^2) = {(w - q_rtn) @ H @ (w - q_rtn) / 2:.6f}")
    print(f"GPTQ: {qch.tolist()}  hata^T H hata / 2 = {(w - qch) @ H @ (w - qch) / 2:.6f}")
    dogru("OBQ yolu = Cholesky yolu", np.abs(qobq - qch).max() < 1e-12)
    dogru("GPTQ hatası < RTN hatası", (w - qch) @ H @ (w - qch) < (w - q_rtn) @ H @ (w - q_rtn))


def bolum_gptq_kontrol(gen):
    baslik("7. GPTQ doğrulaması: Cholesky = saf OBQ, sütun sırası, blok boyutu (sentetik katman)")
    d_in, d_out = 96, 40
    A = sentetik_aktivasyon(2000, d_in, gen)
    W = gen.standard_normal((d_out, d_in)) * 0.05
    H = hessian(A)
    Qc = gptq(W, H, 3, grup=-1, blok=d_in, oran=0.0)
    Qo = obq_saf(W, H, 3, oran=0.0)
    f1 = np.abs(Qc - Qo).max()
    print(f"Cholesky (Algoritma 1) ile saf OBQ (denk. 2-3) çıktıları: en büyük fark {f1:.2e}")
    dogru("Cholesky = saf OBQ (satır başına ızgara, 3-bit, d_in 96)", f1 < 1e-8)
    Qb = gptq(W, H, 3, grup=-1, blok=32, oran=0.0)
    f2 = np.abs(Qc - Qb).max()
    print(f"blok 96 ile blok 32 (tembel toplu güncelleme): en büyük fark {f2:.2e}")
    dogru("tembel toplu güncelleme sonucu değiştirmez", f2 < 1e-8)
    e_rtn = katman_hatasi(W, rtn(W, 3), A)[0]
    e_gptq = katman_hatasi(W, Qc, A)[0]
    print(f"katman hatası ||WX - W_hat X||^2: RTN {e_rtn:.4f}  GPTQ {e_gptq:.4f}  (oran {e_rtn / e_gptq:.2f})")
    # sütun sırası
    rng = np.random.default_rng(TOHUM)
    sirler = {"sıralı": np.arange(d_in), "rastgele": rng.permutation(d_in),
              "azalan H_jj": np.argsort(-np.diag(H))}
    hatalar = {}
    for ad, sr in sirler.items():
        Q = gptq(W, H, 3, grup=-1, blok=d_in, oran=0.0, sira=sr)
        hatalar[ad] = katman_hatasi(W, Q, A)[0]
        print(f"sütun sırası {ad:12s}: hata {hatalar[ad]:.4f}")
    dogru("her sıra RTN'den iyi (keyfi sıra içgörüsü)", all(h < e_rtn for h in hatalar.values()))
    # sönümleme
    for oran in (0.0, 0.01, 0.1, 1.0):
        Q = gptq(W, H, 3, grup=-1, blok=d_in, oran=oran)
        print(f"sönümleme {oran:5.2f}: hata {katman_hatasi(W, Q, A)[0]:.4f}")
    # OBQ ters Hessian'ı dengesiz olabilir; Cholesky: H'nin kötü koşulu
    Hk = hessian(A[:60])           # 60 örnek < 96 boyut: H tekil
    print(f"60 örnek, 96 girdi: H'nin rankı {np.linalg.matrix_rank(Hk)} (<96) -> sönümsüz ters tanımsız")
    Qk = gptq(W, Hk, 3, grup=-1, blok=96, oran=0.01)
    print(f"sönümleme 0,01 ile GPTQ çalışır: hata {katman_hatasi(W, Qk, A)[0]:.4f} (RTN {e_rtn:.4f}); kalibrasyon dışı örnekler (A[60:]) hata {katman_hatasi(W, Qk, A[60:])[0]:.4f} / RTN {katman_hatasi(W, rtn(W, 3), A[60:])[0]:.4f}")
    return e_rtn, e_gptq


def bolum_katman(gen):
    baslik("8. Aynı katmanda çıkış hatası: RTN, GPTQ, AWQ (sentetik, aykırı kanallı)")
    d_in, d_out, grup = 256, 256, 64
    gen2 = np.random.default_rng(TOHUM + 2)
    big = sentetik_aktivasyon(8192, d_in, gen2, aykiri=[(5, 12.0), (77, 9.0), (200, 15.0)])
    A, A_dis = big[:4096], big[4096:]
    W = gen.standard_normal((d_out, d_in)) * 0.05
    H = hessian(A)
    print(f"W {d_out}x{d_in}, grup {grup}; kalibrasyon A 4096x{d_in}; dışarıda tutulan 4096 örnek")
    print(f"{'bit':>3s} {'yöntem':>8s} {'kalib. bağıl hata':>18s} {'dışarı bağıl hata':>18s}")
    sonuc = {}
    for bit in (4, 3):
        Wr = rtn(W, bit, grup)
        Wg = gptq(W, H, bit, grup)
        a_, s_, Wa, egri = awq_ara(W, A, bit, grup)
        for ad, Wh in (("RTN", Wr), ("GPTQ", Wg), ("AWQ", Wa)):
            k, d = katman_hatasi(W, Wh, A)[1], katman_hatasi(W, Wh, A_dis)[1]
            sonuc[(bit, ad)] = (k, d)
            print(f"{bit:3d} {ad:>8s} {k:18.5f} {d:18.5f}" + (f"   (alpha* = {a_:.2f})" if ad == "AWQ" else ""))
    # AWQ eşdeğerlik: nicemlemesiz
    s = np.abs(A).mean(0) ** 0.5
    s /= math.sqrt(s.max() * s.min())
    fark = np.abs((A / s[None, :]) @ (W * s[None, :]).T - A @ W.T).max()
    print(f"AWQ eşdeğerlik (nicemlemesiz): (X/s)(W diag(s))^T - X W^T en büyük fark {fark:.2e}")
    dogru("AWQ dönüşümü işlevi değiştirmez", fark < 1e-9)
    dogru("GPTQ kalibrasyon dışında da RTN'den iyi (4-bit)", sonuc[(4, "GPTQ")][1] < sonuc[(4, "RTN")][1])
    dogru("AWQ RTN'den iyi (4-bit)", sonuc[(4, "AWQ")][1] < sonuc[(4, "RTN")][1])
    # AWQ eğrisi
    a4, s4, _, egri = awq_ara(W, A, 4, grup)
    print("AWQ ızgarası (4-bit): " + "  ".join(f"{a:.2f}:{e:.3e}" for a, e in egri[::2]))
    return sonuc, egri


def bolum_awq_elle():
    baslik("9. AWQ elle örnek: tek kanalı büyütmenin göreli hatası (denk. 2-3)")
    # tek grup, 8 ağırlık; kanal 7 öne çıkan (|x| büyük), w_7 = 0,15 grubun en büyüğü değil
    w = np.array([0.20, -0.35, 0.28, 0.40, -0.12, 0.31, -0.40, 0.15])
    x = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0])
    k = 7
    ust = 2 ** 3 - 1

    def sim(wv):
        s_ = np.abs(wv).max() / ust
        return s_, s_ * np.round(wv / s_)
    D, wh = sim(w)
    print(f"w = {w.tolist()}; x = {x.tolist()}; simetrik 4-bit, Delta = absmax/7 = {D:.6f}; salient kanal {k} (w = {w[k]})")
    print(f"s=1: w_hat = {np.round(wh, 4).tolist()}; kanal {k}: {w[k]:.2f} -> {wh[k]:.4f} (hata {wh[k] - w[k]:+.5f}); çıkış hatası x.(w_hat - w) = {x @ (wh - w):+.5f}; diğer kanallar toplam |hata| {np.abs(np.delete(wh - w, k)).sum():.5f}")
    for s2 in (1.5, 2.0, 3.0):
        sv = np.ones(8)
        sv[k] = s2
        D2, whs = sim(w * sv)
        wh_ef = whs / sv                                 # Q(w s) (x / s) = (Q(w s)/s) x
        print(f"s_7={s2:.1f}: w s_7 = {w[k] * s2:.3f}; Delta' = {D2:.6f} (Delta'/Delta = {D2 / D:.4f}); kanal {k}: w_hat = {wh_ef[k]:.5f} (hata {wh_ef[k] - w[k]:+.5f}); "
              f"çıkış hatası {x @ (wh_ef - w):+.5f}; diğer kanallar toplam |hata| {np.abs(np.delete(wh_ef - w, k)).sum():.5f}")
    # bu tek grup örneği tek bir hata işaretine bağlı; istatistik için 20000 rastgele grup
    gen = np.random.default_rng(TOHUM)
    n = 20000
    Wg = gen.standard_normal((n, 128)) * 0.05
    xg = np.exp(0.3 * gen.standard_normal((n, 128)))
    xg[:, 3] *= 10                                       # kanal 3 aktivasyonu 10 kat
    out = {}
    for s2 in (1.0, 1.5, 2.0, 3.0, 4.0):
        sv = np.ones(128)
        sv[3] = s2
        whs = rtn(Wg * sv, 4, 128, simetrik=True) / sv
        hata = (whs - Wg) * xg
        out[s2] = (float((hata[:, 3] ** 2).mean()), float((np.delete(hata, 3, 1) ** 2).sum(1).mean()))
    print("20000 rastgele grup (128 kanal, kanal 3'te |x| x10), simetrik 4-bit: s -> [kanal-3 çıkış MSE, kalan kanallar toplam MSE]")
    for s2, (a, b) in out.items():
        print(f"  s = {s2:3.1f}: kanal 3 {a:.3e}  kalan {b:.3e}  toplam {a + b:.3e}")
    return out


def bolum_gguf():
    baslik("10. GGUF: blok biçimleri, bit/ağırlık, hata ve dosya başlığı")
    print("bayt / blok ve bit/ağırlık (llama.cpp düzeni; bu ders kaynak notunda değil, kodda bayt sayımıyla):")
    for ad, (n, b) in BLOK_BAYT.items():
        print(f"  {ad:5s}: {n:3d} ağırlık / {b:3d} bayt = {8 * b / n:.4f} bit/ağırlık")
    dogru("Q4_K: 128 + 12 + 2 + 2 = 144 bayt", 128 + 12 + 2 + 2 == BLOK_BAYT["Q4_K"][1])
    dogru("Q6_K: 192 + 16 + 2 = 210 bayt", 192 + 16 + 2 == BLOK_BAYT["Q6_K"][1])
    dogru("Q4_0: 16 + 2 = 18 bayt", 16 + 2 == BLOK_BAYT["Q4_0"][1])
    dogru("Q8_0: 32 + 2 = 34 bayt", 32 + 2 == BLOK_BAYT["Q8_0"][1])
    gen = np.random.default_rng(TOHUM)
    model = gpt8.yukle(aygit="cpu")
    Wgpt = model.bloklar[2].ffn.W2.weight.detach().double().numpy()      # (384, 1024); girdi 1024 = 4 x 256
    Wgau = gen.standard_normal((384, 1024)) * 0.03
    Wgau_o = Wgau.copy()
    Wgau_o[:, gen.choice(1024, 6, replace=False)] *= 6
    print("ortalama kare hata (MSE) / ağırlık varyansı, 4-bit sınıfı biçimler ve 6/8-bit:")
    print(f"{'biçim':>22s} {'bit/ağırlık':>12s} {'N(0,.03²)':>11s} {'+6 aykırı sütun':>16s} {'GPT blok2 W2':>13s}")
    sat = {}
    for ad, bpw, f in (("Q4_0", 4.5, q4_0), ("Q4_K (benzetim)", 4.5, q4_k), ("RTN g32 afin", 4 + 20 / 32, lambda w: rtn(w, 4, 32)),
                       ("RTN g128 afin", 4 + 20 / 128, lambda w: rtn(w, 4, 128)),
                       ("Q6_K (benzetim)", 6.5625, q6_k), ("Q8_0", 8.5, lambda w: q8_0(w)[0])):
        r = []
        for Wt in (Wgau, Wgau_o, Wgpt):
            Wt = Wt.copy()
            Wh = f(Wt.reshape(-1)) if ad.startswith(("Q4_0", "Q4_K", "Q6_K", "Q8")) else f(Wt)
            Wh = Wh.reshape(Wt.shape)
            r.append(float(np.mean((Wh - Wt) ** 2) / Wt.var()))
        sat[ad] = (bpw, r)
        print(f"{ad:>22s} {bpw:12.4f} {r[0]:11.3e} {r[1]:16.3e} {r[2]:13.3e}")
    dogru("Q4_K, Q4_0'dan düşük hata (GPT W2)", sat["Q4_K (benzetim)"][1][2] < sat["Q4_0"][1][2])
    dogru("Q6_K < Q4_K < Q4_0 hata sırası", sat["Q6_K (benzetim)"][1][2] < sat["Q4_K (benzetim)"][1][2] < sat["Q4_0"][1][2])
    # dosya
    q, ham = q8_0(Wgpt[:4, :64].reshape(-1))
    fyol = CIKTI / "0015_deneme.gguf"
    boyut = gguf_yaz(fyol, [("general.architecture", 8, "llama"), ("general.name", 8, "ders15-deneme"), ("llama.block_count", 4, 6),
                            ("llama.rope.freq_base", 6, 10000.0)],
                     [("blk.2.ffn_down.weight", [64, 4], "Q8_0", ham.tobytes()),
                      ("token_embd.weight", [8, 2], "F32", np.arange(16, dtype=np.float32).tobytes())])
    b, surum, kv, tens, veri0 = gguf_oku(fyol)
    print(f"dosya: {fyol.name}, {boyut} bayt; magic {b[:4]!r}, sürüm {surum}, tensor {len(tens)}, üst veri {len(kv)}")
    for k, v in kv.items():
        print(f"  üst veri {k} = {v!r}")
    for ad, boy, tur, ofs in tens:
        print(f"  tensor {ad}: ne = {boy} (ne[0] en hızlı = girdi ekseni), tür kodu {tur}, ofset {ofs} (veri bölgesi {veri0}. bayttan)")
    ad, boy, tur, ofs = tens[0]
    n_blok = boy[0] * boy[1] // 32
    ham2 = np.frombuffer(b, dtype=np.uint8, count=n_blok * 34, offset=veri0 + ofs).reshape(n_blok, 34)
    d = ham2[:, :2].copy().view(np.float16).astype(np.float64)
    qq = ham2[:, 2:].copy().view(np.int8).astype(np.float64)
    geri = (d * qq).reshape(4, 64)
    ilk = Wgpt[:4, :64]
    print(f"Q8_0 tensoru dosyadan okundu ve açıldı: en büyük |hata| {np.abs(geri - ilk).max():.2e} (<= d/2 = {float(d.max()) / 2:.2e})")
    dogru("GGUF yaz-oku-aç turu", np.abs(geri - ilk).max() <= float(d.max()) / 2 * 1.01 and tens[1][1] == [8, 2] and veri0 % 32 == 0)
    return sat


def bolum_gpt(egitim, dogr):
    baslik("12. Ders 0008 GPT'sini nicemle: doğrulama kaybı ve perplexity (fp32, Ders 0008 pencereleri)")
    yuk = lambda: gpt8.yukle(aygit=AYGIT).eval()          # noqa: E731
    model = yuk()
    gen = None
    base = dogr_kayip(model, dogr)
    print(f"fp32 doğrulama kaybı {base:.4f}, perplexity {math.exp(base):.3f}  (Ders 0008'in bf16 autocast ölçümü farklı çıkabilir)")
    n_nic = sum(m.weight.numel() for b in model.bloklar for _, m in dogrusal_listesi(b))
    n_tum = sum(p.numel() for p in model.parameters())
    print(f"nicemlenen doğrusal ağırlık {n_nic / 1e6:.2f} M / toplam {n_tum / 1e6:.2f} M (gömme+çıkış başı bağlı, fp32 kalır)")
    print(f"{'bit':>3s} {'yöntem':>10s} {'grup':>6s} {'val kaybı':>10s} {'Δ kayıp':>9s} {'ppl':>8s} {'Δ ppl':>8s} {'süre s':>7s}")
    tablo = []
    for bit in (4, 3, 2):
        for yontem, grup in (("rtn", -1), ("rtn", 128), ("gptq", 128), ("awq", 128)):
            t0 = time.perf_counter()
            m = modeli_nicemle(yuk, egitim, yontem, bit, grup)
            kayip = dogr_kayip(m, dogr)
            sure = time.perf_counter() - t0
            tablo.append((bit, yontem, grup, kayip))
            print(f"{bit:3d} {yontem:>10s} {('satır' if grup <= 0 else grup):>6} {kayip:10.4f} {kayip - base:+9.4f} {math.exp(kayip):8.3f} {math.exp(kayip) - math.exp(base):+8.3f} {sure:7.1f}")
            del m
            torch.cuda.empty_cache()
    return base, tablo


def bolum_katman_gpt(egitim):
    baslik("11. Gerçek katmanda GPTQ ve RTN: blok 2, W2 (aşağı izdüşüm) ve W1, 4-bit g128 ve 3-bit g128")
    model = gpt8.yukle(aygit=AYGIT).eval()
    kal = kalibrasyon(model, egitim, blok_idx=2)
    sonuc = []
    print(f"{'katman':>6s} {'bit':>3s} {'RTN bağıl hata':>15s} {'GPTQ':>10s} {'AWQ':>10s} {'alpha*':>7s}")
    for ad in ("W_qkv", "W_o", "W1", "W2"):
        mod = dict(dogrusal_listesi(model.bloklar[2]))[ad]
        W = mod.weight.detach().double().cpu().numpy()
        A = kal[(2, ad)]["A"]
        H = kal[(2, ad)]["H"]
        for bit in (4, 3):
            hr = katman_hatasi(W, rtn(W, bit, 128), A)[1]
            hg = katman_hatasi(W, gptq(W, H, bit, 128), A)[1]
            al, _, Wa, _ = awq_ara(W, A, bit, 128)
            ha = katman_hatasi(W, Wa, A)[1]
            sonuc.append((ad, bit, hr, hg, ha))
            print(f"{ad:>6s} {bit:3d} {hr:15.5f} {hg:10.5f} {ha:10.5f} {al:7.2f}")
    return sonuc


def sekiller(grup_sonuc, katman_sonuc, egri, gpt_tablo, base, ozet):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    g = [x for x in grup_sonuc if x[0] > 0]
    ax[0].plot([x[0] for x in g], [x[1] for x in g], "o-", label="grup başına ölçek")
    ax[0].axhline(grup_sonuc[0][1], color="gray", ls="--", label="satır başına tek ölçek")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("grup boyutu")
    ax[0].set_ylabel("MSE (4-bit RTN)")
    ax[0].set_title("Grup boyutu ve hata (aykırı sütunlu W)")
    ax[0].legend()
    bit = [4, 3]
    gen_w = 0.25
    for i, ad in enumerate(("RTN", "GPTQ", "AWQ")):
        ax[1].bar(np.arange(2) + (i - 1) * gen_w, [katman_sonuc[(b, ad)][1] for b in bit], gen_w, label=ad)
    ax[1].set_xticks(range(2))
    ax[1].set_xticklabels(["4-bit", "3-bit"])
    ax[1].set_yscale("log")
    ax[1].set_ylabel("bağıl çıkış hatası (kalibrasyon dışı)")
    ax[1].set_title("Sentetik katman: yöntem karşılaştırması")
    ax[1].legend()
    ax[2].plot([a for a, _ in egri], [e for _, e in egri], "o-")
    ax[2].set_xlabel("alpha (s = sX^alpha)")
    ax[2].set_ylabel("çıkış MSE")
    ax[2].set_title("AWQ ölçek araması (4-bit)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_katman_hatasi.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    etiket = [f"{b}-bit\n{y}\n{'satır' if g <= 0 else 'g' + str(g)}" for b, y, g, _ in gpt_tablo]
    renk = {"rtn": "tab:gray", "gptq": "tab:blue", "awq": "tab:orange"}
    ax[0].bar(range(len(gpt_tablo)), [math.exp(k) for *_, k in gpt_tablo], color=[renk[y] for _, y, _, _ in gpt_tablo])
    ax[0].axhline(math.exp(base), color="k", ls="--", label=f"fp32 {math.exp(base):.2f}")
    ax[0].set_xticks(range(len(gpt_tablo)))
    ax[0].set_xticklabels(etiket, fontsize=7)
    ax[0].set_ylabel("doğrulama perplexity")
    ax[0].set_title("Ders 0008 GPT'si, nicemlenmiş")
    ax[0].legend()
    ax[1].bar([f"{bi}:{ad}" for bi, ad, *_ in ozet], [mx for _, _, mx, *_ in ozet], color="tab:purple")
    ax[1].axhline(6.0, color="r", ls="--", label="LLM.int8() eşiği 6,0")
    ax[1].tick_params(axis="x", rotation=90, labelsize=7)
    ax[1].set_ylabel("kanal başına en büyük |a|")
    ax[1].set_title("GPT girdilerinde aykırı kanal")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_gpt_nicemleme.png", dpi=110)
    plt.close(fig)
    print("şekiller: 0015_katman_hatasi.png, 0015_gpt_nicemleme.png")


def main():
    t0 = time.time()
    np.random.seed(TOHUM)
    torch.manual_seed(TOHUM)
    baslik("1. Kurulum")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, NumPy {np.__version__}, aygıt {torch.cuda.get_device_name(0) if AYGIT == 'cuda' else 'cpu'}")
    gen = np.random.default_rng(TOHUM)
    egitim = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    model = gpt8.yukle(aygit=AYGIT).eval()
    bolum_elle()
    bolum_bellek()
    grup_sonuc = bolum_grup(gen)
    kal, ozet, _ = bolum_aykiri(model, egitim)
    bolum_gptq_elle()
    bolum_gptq_kontrol(gen)
    katman_sonuc, egri = bolum_katman(gen)
    bolum_awq_elle()
    bolum_gguf()
    bolum_katman_gpt(egitim)
    base, tablo = bolum_gpt(egitim, dogr)
    sekiller(grup_sonuc, katman_sonuc, egri, tablo, base, ozet)
    if AYGIT == "cuda":
        print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"toplam süre {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
