"""Ders 0033 — Mekanistik yorumlanabilirliğe giriş.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0033_mekanistik_yorumlanabilirlik.py > asama-7/kod/cikti/0033_cikti.txt
Model 1: GPT-2 small (124 M), TransformerLens 4 (TransformerBridge + uyumluluk kipi). Bölüm 1-7.
Model 2: Ders 0008'in GPT'si (asama-7/kod/cikti/0008_gpt.pt, 11 M), artık akışında SAE. Bölüm 9.
Bölüm 8: Süperpozisyon oyuncağı. Tohum sabit (33). Tepe GPU belleği 6 GB altında.
"""
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri" / "tinyshakespeare.txt"
sys.path.insert(0, str(KOD))
SEED = 33
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def kontrol(ad, kosul, ayrinti=""):
    """Doğrulama satırı yazar; koşul tutmazsa betiği durdurur."""
    print(f"  [{'TAMAM' if kosul else 'HATA'}] {ad}{(' — ' + ayrinti) if ayrinti else ''}")
    if not kosul:
        sys.exit(1)


def baslik(metin):
    print(f"\n=== {metin} ===")


def uretec(tohum):
    return torch.Generator().manual_seed(tohum)


# ---------------------------------------------------------------------------
# GPT-2 small, TransformerLens 4
# ---------------------------------------------------------------------------
def gpt2_yukle():
    from transformer_lens import TransformerBridge
    m = TransformerBridge.boot_transformers("gpt2", device=DEV)
    m.enable_compatibility_mode()      # LN ağırlıklarını katlar, yazan ağırlıkları ortalar (TL3 sayıları)
    m.eval()
    return m


def ln_norm(x):
    """LayerNorm'un yalnız normalleştirme kısmı (ağırlık ve sapma W_U'ya katlı): (x - ort) / sqrt(var + eps)."""
    x = x - x.mean(-1, keepdim=True)
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()


def logit_hesapla(model, x):
    return ln_norm(x) @ model.W_U + model.b_U


def son_konum(t):
    """(B, T, d) ya da (T, d) etkinleştirmenin son konumu -> (B, d)."""
    return t[:, -1] if t.ndim == 3 else t[-1][None]


# ---------------------------------------------------------------------------
# Bölüm 1: Artık akışın ayrışması
# ---------------------------------------------------------------------------
IOI_ISTEM = "When Mary and John went to the store, John gave a drink to"


def bolum_ayrisma(model):
    baslik("1. Artık akışın blok çıkışlarının toplamı olarak ayrışması")
    L = model.cfg.n_layers
    toks = model.to_tokens(IOI_ISTEM)
    logit, cache = model.run_with_cache(toks)
    print(f"istem: {IOI_ISTEM!r}; token sayısı (BOS dahil): {toks.shape[1]}")
    print("token'lar:", [model.to_string(t) for t in toks[0]])
    emb, pos = son_konum(cache["hook_embed"]), son_konum(cache["hook_pos_embed"])
    attn = [son_konum(cache[f"blocks.{l}.hook_attn_out"]) for l in range(L)]
    mlp = [son_konum(cache[f"blocks.{l}.hook_mlp_out"]) for l in range(L)]
    toplam = emb + pos + sum(attn) + sum(mlp)
    son = son_konum(cache[f"blocks.{L - 1}.hook_resid_post"])
    fark = (toplam - son).abs().max().item()
    boy = son.abs().max().item()
    print(f"terim sayısı: 1 (gömme) + 1 (konum) + {L} (dikkat) + {L} (MLP) = {2 + 2 * L}")
    kontrol("embed + pos + Σ attn_out + Σ mlp_out = resid_post[11]", fark < 1e-3 * boy,
            f"en büyük mutlak fark {fark:.2e}, en büyük eleman {boy:.1f}")
    # ara nokta: resid_mid = resid_pre + attn_out
    ara = son_konum(cache["blocks.5.hook_resid_pre"]) + attn[5]
    fark2 = (ara - son_konum(cache["blocks.5.hook_resid_mid"])).abs().max().item()
    kontrol("resid_mid[5] = resid_pre[5] + attn_out[5]", fark2 < 1e-3, f"fark {fark2:.2e}")
    # son LN + açma: ayrışmadan logit
    lg = logit_hesapla(model, toplam)[0]
    fark3 = (lg - logit[0, -1]).abs().max().item()
    kontrol("açma(LN(toplam)) = modelin logit'i", fark3 < 1e-2, f"en büyük logit farkı {fark3:.2e}")
    ort = max(c.mean().abs().item() for c in [emb, pos] + attn + mlp)
    print(f"bileşen vektörlerinin en büyük |ortalaması| (merkezlenmiş yazma ağırlıkları): {ort:.2e}")
    print("normlar ||bileşen|| son konumda: gömme {:.1f}, konum {:.1f}, dikkat 0: {:.1f}, MLP 0: {:.1f}, "
          "dikkat 9: {:.1f}, MLP 11: {:.1f}; resid_post[11]: {:.1f}".format(
              emb.norm(), pos.norm(), attn[0].norm(), mlp[0].norm(), attn[9].norm(), mlp[11].norm(), son.norm()))


# ---------------------------------------------------------------------------
# Bölüm 2: Logit merceği
# ---------------------------------------------------------------------------
LENS_ISTEMLER = [(IOI_ISTEM, " Mary"), ("Paris is the capital of France. Berlin is the capital of", " Germany")]


def bolum_logit_mercegi(model):
    baslik("2. Logit merceği (logit lens)")
    L = model.cfg.n_layers
    sonuclar = []
    for istem, hedef in LENS_ISTEMLER:
        toks = model.to_tokens(istem)
        logit, cache = model.run_with_cache(toks)
        h_id = model.to_tokens(hedef, prepend_bos=False)[0, 0].item()
        durumlar = [("gömme+konum", son_konum(cache["blocks.0.hook_resid_pre"]))]
        durumlar += [(f"blok {l}", son_konum(cache[f"blocks.{l}.hook_resid_post"])) for l in range(L)]
        print(f"\nistem: {istem!r}; hedef {hedef!r} (id {h_id})")
        print(f"{'durum':<12}{'en olası':<12}{'p(en olası)':>12}{'p(hedef)':>12}{'hedef sırası':>14}")
        p_hedef, sira = [], []
        for ad, x in durumlar:
            p = logit_hesapla(model, x)[0].softmax(-1)
            en = p.argmax().item()
            s = (p > p[h_id]).sum().item() + 1
            p_hedef.append(p[h_id].item())
            sira.append(s)
            print(f"{ad:<12}{model.to_string(en)!r:<12}{p[en].item():>12.4f}{p[h_id].item():>12.4f}{s:>14d}")
        fark = (logit_hesapla(model, durumlar[-1][1])[0] - logit[0, -1]).abs().max().item()
        kontrol("son durum (blok 11) merceği = modelin logit'i", fark < 1e-2, f"fark {fark:.2e}")
        sonuclar.append((istem, hedef, p_hedef, sira))
    return sonuclar


# ---------------------------------------------------------------------------
# Bölüm 3: Doğrudan logit katkısı, IOI
# ---------------------------------------------------------------------------
ISIMLER = [" Mary", " John", " Tom", " Anna", " James", " Sarah", " David", " Emma", " Mark", " Laura"]
SABLONLAR = ["When {a} and {b} went to the store, {b} gave a drink to",
             "Then, {a} and {b} had a lot of fun at the school. {b} gave a bone to"]


def ioi_veri(model, n=48, tohum=SEED):
    g = np.random.default_rng(tohum)
    for i in ISIMLER:
        assert model.to_tokens(i, prepend_bos=False).shape[1] == 1, i
    metinler, io_id, s_id, tur = [], [], [], []
    for k in range(n):
        io, s = g.choice(len(ISIMLER), 2, replace=False)
        io_ad, s_ad = ISIMLER[io].strip(), ISIMLER[s].strip()
        sab = SABLONLAR[k % 2]
        abba = (k // 2) % 2 == 0       # ABBA: "A ve B ... B verdi"; BABA: "B ve A ... B verdi"
        sab2 = sab if abba else sab.replace("{a} and {b}", "{b} and {a}")
        metinler.append(sab2.format(a=io_ad, b=s_ad))
        tur.append("ABBA" if abba else "BABA")
        io_id.append(model.to_tokens(ISIMLER[io], prepend_bos=False)[0, 0].item())
        s_id.append(model.to_tokens(ISIMLER[s], prepend_bos=False)[0, 0].item())
    toks = model.to_tokens(metinler)
    return metinler, toks, torch.tensor(io_id, device=toks.device), torch.tensor(s_id, device=toks.device), tur


def bolum_dla(model):
    baslik("3. Doğrudan logit katkısı (DLA) ve dolaylı nesne tanıma (IOI)")
    L, H = model.cfg.n_layers, model.cfg.n_heads
    metinler, toks, io, s, tur = ioi_veri(model)
    B = toks.shape[0]
    print(f"{B} istem, {toks.shape[1]} token (BOS dahil), iki şablon, ABBA ve BABA düzeni; ilk iki istem:")
    for m in metinler[:2]:
        print("  ", m)
    logit, cache = model.run_with_cache(toks)
    ld = logit[:, -1].gather(1, io[:, None])[:, 0] - logit[:, -1].gather(1, s[:, None])[:, 0]
    dogru = (logit[:, -1].argmax(-1) == io).float().mean().item()
    print(f"ortalama logit farkı (IO - S) = {ld.mean().item():.3f}; en olası token = IO oranı {dogru:.3f}")
    w = (model.W_U.T[io] - model.W_U.T[s])                       # (B, d)
    son = son_konum(cache[f"blocks.{L - 1}.hook_resid_post"])
    ol = (son - son.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()   # LN ölçeği (B, 1)

    def katki(v):                                                 # v: (B, d) bileşen -> (B,)
        return ((v - v.mean(-1, keepdim=True)) / ol * w).sum(-1)

    emb, pos = katki(son_konum(cache["hook_embed"])), katki(son_konum(cache["hook_pos_embed"]))
    bo = katki(model.b_O.sum(0)[None].expand(B, -1))
    kafa = torch.zeros(L, H, device=toks.device)
    mlp = torch.zeros(L, device=toks.device)
    for l in range(L):
        z = cache[f"blocks.{l}.attn.hook_z"][:, -1]               # (B, H, dh)
        sonuc = torch.einsum("bhd,hdm->bhm", z, model.W_O[l])     # (B, H, d)
        for h in range(H):
            kafa[l, h] = katki(sonuc[:, h]).mean()
        mlp[l] = katki(son_konum(cache[f"blocks.{l}.hook_mlp_out"])).mean()
    sapma = (model.b_U[io] - model.b_U[s]).mean()
    toplam = emb.mean() + pos.mean() + bo.mean() + kafa.sum() + mlp.sum() + sapma
    kontrol("Σ katkılar + b_U farkı = logit farkı", abs(toplam.item() - ld.mean().item()) < 1e-2,
            f"toplam {toplam.item():.4f}, logit farkı {ld.mean().item():.4f}")
    print(f"gömme {emb.mean().item():+.3f}, konum {pos.mean().item():+.3f}, b_O {bo.mean().item():+.3f}, "
          f"b_U farkı {sapma.item():+.3f}, Σ dikkat başlıkları {kafa.sum().item():+.3f}, Σ MLP {mlp.sum().item():+.3f}")
    duz = [(kafa[l, h].item(), l, h) for l in range(L) for h in range(H)]
    duz.sort(reverse=True)
    print("en büyük pozitif başlıklar (L.H: katkı):", ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in duz[:6]))
    print("en büyük negatif başlıklar:", ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in duz[::-1][:4]))
    print("MLP katkıları (katman: katkı):", ", ".join(f"{l}: {mlp[l].item():+.2f}" for l in range(L)))
    return kafa.cpu().numpy()


# ---------------------------------------------------------------------------
# Bölüm 4: İndüksiyon başlıkları
# ---------------------------------------------------------------------------
def tekrar_dizisi(model, B=32, L=50, tohum=SEED):
    """[BOS] X X: X, [1000, 50000) aralığında düzgün rastgele L token. Ayrıca bozuk ikinci yarı için Y."""
    g = uretec(tohum)
    bos = model.tokenizer.bos_token_id
    X = torch.randint(1000, 50000, (B, L), generator=g)
    Y = torch.randint(1000, 50000, (B, L), generator=g)
    b = torch.full((B, 1), bos)
    return torch.cat([b, X, X], 1).to(DEV), torch.cat([b, X, Y], 1).to(DEV), X.to(DEV), Y.to(DEV)


def kayip_konumlar(logit, toks):
    """Her konumda bir sonraki token'ın kaybı: (B, T-1); konum q, toks[q+1]'i tahmin eder."""
    lp = logit[:, :-1].float().log_softmax(-1)
    return -lp.gather(2, toks[:, 1:, None])[..., 0]


def bolum_induksiyon(model, L=50):
    baslik("4. İndüksiyon başlıkları: tekrar eden rastgele dizi")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, _, X, _ = tekrar_dizisi(model, L=L)
    B, T = temiz.shape
    isim = lambda n: n.endswith("hook_pattern")                   # noqa: E731
    isim2 = lambda n: n.endswith("hook_pattern") or n.endswith("attn.hook_z") or n.endswith("blocks.11.hook_resid_post")  # noqa: E731
    logit, cache = model.run_with_cache(temiz, names_filter=isim2)
    kay = kayip_konumlar(logit, temiz)
    ilk = kay[:, 1:L].mean().item()                               # q=1..L-1: X_2..X_L (BOS -> X_1 hariç)
    ikinci = kay[:, L + 1:2 * L].mean().item()                    # q=L+1..2L-1: ikinci kopya, X_2..X_L
    print(f"dizi: [BOS] X X, |X| = {L}, toplam {T} token, B = {B}")
    print(f"ortalama kayıp, ilk yarı: {ilk:.3f} nat; ikinci yarı: {ikinci:.3f} nat; fark {ikinci - ilk:+.3f}; "
          f"düzgün kayıp ln(50257) = {np.log(50257):.3f}")
    kontrol("ikinci yarı kaybı ilk yarıdan en az 5 nat düşük", ikinci < ilk - 5)
    ind = torch.zeros(nL, H)
    onc = torch.zeros(nL, H)
    for l in range(nL):
        p = cache[f"blocks.{l}.attn.hook_pattern"]                # (B, H, T, T)
        d = torch.diagonal(p, offset=-(L - 1), dim1=-2, dim2=-1)  # (B, H, T-L+1): sorgu q, anahtar q-(L-1)
        ind[l] = d[..., 2:L + 1].mean((0, -1)).cpu()              # q = L+1 .. 2L-1
        onc[l] = torch.diagonal(p, offset=-1, dim1=-2, dim2=-1).mean((0, -1)).cpu()
    duz = sorted(((ind[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("indüksiyon puanı (ikinci yarıda q -> q-(L-1) dikkati), en yüksek 8 başlık:")
    for v, l, h in duz[:8]:
        print(f"  başlık {l}.{h}: puan {v:.3f}; önceki-token puanı {onc[l, h].item():.3f}")
    ayri = [(l, h) for _, l, h in duz if ind[l, h] > 0.4]
    print(f"puanı > 0,4 olan başlık sayısı: {len(ayri)} / {nL * H}; medyan puan {ind.median().item():.4f}")
    # kopyalama: başlığın çıktısı, dikkat ettiği (sonraki) token'ın logit'ini yükseltiyor mu? (2209.11895: "Copying")
    son = cache["blocks.11.hook_resid_post"][:, L + 1:2 * L]
    sig = (son - son.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()     # LN ölçeği (B, L-1, 1)
    hedef = temiz[:, L + 2:2 * L + 1]                                                        # sonraki token = X_{j+1}
    w = model.W_U.T[hedef] - model.W_U.T.mean(0)                                             # (B, L-1, d)
    dla = torch.zeros(nL, H)
    for l in range(nL):
        o = torch.einsum("bqhd,hdm->bqhm", cache[f"blocks.{l}.attn.hook_z"][:, L + 1:2 * L], model.W_O[l])
        o = o - o.mean(-1, keepdim=True)
        dla[l] = torch.einsum("bqhm,bqm->bqh", o / sig[:, :, None, :], w).mean((0, 1)).cpu()
    dd = sorted(((dla[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("kopyalama: başlığın doğrudan logit katkısı (doğru sonraki token logit'i - ortalama logit), ikinci yarı, en yüksek 8:")
    print("  " + ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in dd[:8]))
    print("  indüksiyon puanı yüksek 5 başlığın katkısı:", ", ".join(f"{l}.{h}: {dla[l, h].item():+.2f}" for _, l, h in duz[:5]))
    onc_duz = sorted(((onc[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("önceki-token puanı en yüksek 4 başlık:", ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in onc_duz[:4]))
    return ind.numpy(), onc.numpy(), duz, onc_duz


# ---------------------------------------------------------------------------
# Bölüm 5: QK ve OV devreleri, K-bileşimi
# ---------------------------------------------------------------------------
def bolum_devre(model, ind, onc, duz, onc_duz, L=50):
    baslik("5. QK ve OV devreleri; önceki-token başlığı ile K-bileşimi")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    _, ih, hh = duz[0]
    ihead = (ih, hh)
    temiz, _, _, _ = tekrar_dizisi(model, B=8, L=L)
    isim = lambda n: any(n.endswith(s) for s in ("hook_pattern", "hook_v", "hook_z", "ln1.hook_normalized"))  # noqa: E731
    _, cache = model.run_with_cache(temiz, names_filter=isim)
    l, h = ihead
    pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h]            # (B, T, T)
    v = cache[f"blocks.{l}.attn.hook_v"][:, :, h]                 # (B, T, dh)
    z = cache[f"blocks.{l}.attn.hook_z"][:, :, h]                 # (B, T, dh)
    n = cache[f"blocks.{l}.ln1.hook_normalized"]                  # (B, T, d)
    f1 = (torch.einsum("bqk,bkd->bqd", pat, v) - z).abs().max().item()
    kontrol(f"başlık {l}.{h}: z = A v", f1 < 1e-4, f"fark {f1:.2e}")
    v2 = n @ model.W_V[l, h] + model.b_V[l, h]
    f2 = (v2 - v).abs().max().item()
    kontrol(f"başlık {l}.{h}: v = n W_V + b_V", f2 < 1e-3, f"fark {f2:.2e}")
    # QK: puan = (n_q W_Q + b_Q)(n_k W_K + b_K)^T / sqrt(d_h), nedensel maske, softmax
    q = n @ model.W_Q[l, h] + model.b_Q[l, h]
    k = n @ model.W_K[l, h] + model.b_K[l, h]
    sk = q @ k.transpose(1, 2) / np.sqrt(model.cfg.d_head)
    T = sk.shape[1]
    maske = torch.triu(torch.ones(T, T, device=sk.device), 1).bool()
    pat2 = sk.masked_fill(maske, float("-inf")).softmax(-1)
    f3 = (pat2 - pat).abs().max().item()
    kontrol(f"başlık {l}.{h}: A = softmax(maske(q k^T / √d_h))", f3 < 1e-4, f"fark {f3:.2e}")
    print("QK devresi W_QK = W_Q W_K^T, OV devresi W_OV = W_V W_O; boyutlar:",
          tuple((model.W_Q[l, h] @ model.W_K[l, h].T).shape), tuple((model.W_V[l, h] @ model.W_O[l, h]).shape),
          "; rütbeler:", torch.linalg.matrix_rank(model.W_Q[l, h] @ model.W_K[l, h].T).item(),
          torch.linalg.matrix_rank(model.W_V[l, h] @ model.W_O[l, h]).item())

    # K-bileşimi: W_QK(h2) W_OV(h1)^T, h2 = en iyi dört indüksiyon başlığı, h1 = önceki katmanların her başlığı
    for _, l2, h2 in duz[:4]:
        WQK = model.W_Q[l2, h2] @ model.W_K[l2, h2].T                 # (d, d)
        skor, adlar = [], []
        for a in range(l2):
            for b in range(H):
                OV = model.W_V[a, b] @ model.W_O[a, b]                # (d, d)
                skor.append((WQK @ OV.T).norm() / (WQK.norm() * OV.norm()))
                adlar.append((a, b))
        skor = torch.stack(skor).cpu().numpy()
        sira = np.argsort(-skor)
        i411 = adlar.index((4, 11))
        print(f"K-bileşim skoru, h2 = {l2}.{h2} ({len(adlar)} önceki başlık): medyan {np.median(skor):.4f}; "
              f"en yüksek 3: " + ", ".join(f"{adlar[i][0]}.{adlar[i][1]}: {skor[i]:.4f}" for i in sira[:3])
              + f"; 4.11: {skor[i411]:.4f}, sıra {int((skor > skor[i411]).sum()) + 1}")


# ---------------------------------------------------------------------------
# Bölüm 6: Aktivasyon yamama
# ---------------------------------------------------------------------------
def metrik(logit, hedef_dogru, hedef_yanlis, L):
    """İkinci yarıda q = L+1..2L-1 için logit(doğru) - logit(yanlış) ortalaması."""
    lg = logit[:, L + 1:2 * L].float()                            # (B, L-1, V)
    a = lg.gather(2, hedef_dogru[:, :, None])[..., 0]
    b = lg.gather(2, hedef_yanlis[:, :, None])[..., 0]
    return (a - b).mean().item()


def bolum_yamama(model, duz, L=50):
    baslik("6. Aktivasyon yamama: [A A] temiz, [A B] bozuk")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, bozuk, X, Y = tekrar_dizisi(model, L=L)
    # q konumunda token toks[q]; temiz sonraki = X_{q-L+1} = toks[q+1], bozuk sonraki = Y_{q-L+1} = bozuk[q+1]
    dogru = temiz[:, L + 2:2 * L + 1]                              # q+1, q=L+1..2L-1
    yanlis = bozuk[:, L + 2:2 * L + 1]
    z_isim = lambda n: n.endswith("attn.hook_z") or n.endswith("hook_mlp_out")   # noqa: E731
    lg_t, cache_t = model.run_with_cache(temiz, names_filter=z_isim)
    lg_b = model(bozuk)
    m_t, m_b = metrik(lg_t, dogru, yanlis, L), metrik(lg_b, dogru, yanlis, L)
    print(f"logit farkı (doğru - yanlış): temiz {m_t:.3f}, bozuk {m_b:.3f}")
    kontrol("temiz farkı bozuk farktan büyük", m_t > m_b + 5)

    def norm(m):
        return (m - m_b) / (m_t - m_b)

    harita = np.zeros((nL, H))
    for l in range(nL):
        z_t = cache_t[f"blocks.{l}.attn.hook_z"]
        for h in range(H):
            def kanca(act, hook=None, h=h, z_t=z_t):
                act = act.clone()
                act[:, :, h] = z_t[:, :, h]
                return act
            lg = model.run_with_hooks(bozuk, fwd_hooks=[(f"blocks.{l}.attn.hook_z", kanca)])
            harita[l, h] = norm(metrik(lg, dogru, yanlis, L))
    mlp_etki = np.zeros(nL)
    for l in range(nL):
        def kanca_m(act, hook=None, l=l):
            return cache_t[f"blocks.{l}.hook_mlp_out"].clone()
        lg = model.run_with_hooks(bozuk, fwd_hooks=[(f"blocks.{l}.hook_mlp_out", kanca_m)])
        mlp_etki[l] = norm(metrik(lg, dogru, yanlis, L))
    srt = sorted(((harita[l, h], l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("yamanan başlık başına normalleşmiş etki (0 = bozuk, 1 = temiz), en yüksek 8:")
    print("  " + ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in srt[:8]))
    print("en düşük 3:", ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in srt[::-1][:3]))
    print("MLP çıkışı yamama (katman: etki):", ", ".join(f"{l}: {mlp_etki[l]:.3f}" for l in range(nL)))
    _, ih, hh = duz[0]
    print(f"en yüksek indüksiyon puanlı başlık {ih}.{hh}: tek başına yamama etkisi {harita[ih, hh]:.3f}")
    ilk5 = [(l, h) for _, l, h in duz[:5]]

    kancalar = []
    for l in sorted(set(a for a, _ in ilk5)):
        hs = [h for a, h in ilk5 if a == l]
        z_t = cache_t[f"blocks.{l}.attn.hook_z"]

        def kk(act, hook=None, hs=hs, z_t=z_t):
            act = act.clone()
            for h in hs:
                act[:, :, h] = z_t[:, :, h]
            return act
        kancalar.append((f"blocks.{l}.attn.hook_z", kk))
    lg = model.run_with_hooks(bozuk, fwd_hooks=kancalar)
    print(f"en yüksek 5 indüksiyon başlığı birlikte ({', '.join(f'{a}.{b}' for a, b in ilk5)}): etki {norm(metrik(lg, dogru, yanlis, L)):.3f}")
    # nedensel çapraz kontrol: temiz çalışmada aynı başlıkları bozuk z ile değiştir (gürültü verme)
    lg_b_cache = model.run_with_cache(bozuk, names_filter=lambda n: n.endswith("attn.hook_z"))[1]
    kancalar2 = []
    for l in sorted(set(a for a, _ in ilk5)):
        hs = [h for a, h in ilk5 if a == l]
        z_b = lg_b_cache[f"blocks.{l}.attn.hook_z"]

        def kk2(act, hook=None, hs=hs, z_b=z_b):
            act = act.clone()
            for h in hs:
                act[:, :, h] = z_b[:, :, h]
            return act
        kancalar2.append((f"blocks.{l}.attn.hook_z", kk2))
    lg2 = model.run_with_hooks(temiz, fwd_hooks=kancalar2)
    print(f"ters yön (gürültü verme): temiz çalışmaya bozuk z yamandı; kalan fark {metrik(lg2, dogru, yanlis, L):.3f} "
          f"(temiz {m_t:.3f}; düşen pay {(m_t - metrik(lg2, dogru, yanlis, L)) / (m_t - m_b):.3f})")
    return harita


# ---------------------------------------------------------------------------
# Bölüm 7: Ablation: sıfır ve ortalama
# ---------------------------------------------------------------------------
def bolum_ablation(model, ind, duz, onc_duz, L=50):
    baslik("7. Sıfır ve ortalama ablation")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, _, _, _ = tekrar_dizisi(model, L=L)
    z_isim = lambda n: n.endswith("attn.hook_z")                  # noqa: E731
    lg0, cache = model.run_with_cache(temiz, names_filter=z_isim)
    k0 = kayip_konumlar(lg0, temiz)[:, L + 1:2 * L].mean().item()
    ilk5 = [(l, h) for _, l, h in duz[:5]]
    g = np.random.default_rng(SEED)
    zayif = [(l, h) for l in range(nL) for h in range(H) if ind[l, h] < 0.05]
    kontrol_baslik = [zayif[i] for i in g.choice(len(zayif), 5, replace=False)]

    def ablate(kume, tip):
        by = {}
        for l, h in kume:
            by.setdefault(l, []).append(h)
        kancalar = []
        for l, hs in by.items():
            ort = cache[f"blocks.{l}.attn.hook_z"].mean(0, keepdim=True)

            def kk(act, hook=None, hs=hs, ort=ort):
                act = act.clone()
                for h in hs:
                    act[:, :, h] = 0.0 if tip == "sıfır" else ort[:, :, h]
                return act
            kancalar.append((f"blocks.{l}.attn.hook_z", kk))
        lg = model.run_with_hooks(temiz, fwd_hooks=kancalar)
        return kayip_konumlar(lg, temiz)[:, L + 1:2 * L].mean().item()

    print(f"ikinci yarı kaybı (temiz): {k0:.3f} nat")
    print(f"{'küme':<34}{'sıfır':>8}{'ortalama':>10}")
    sonuc = {}
    for ad, kume in [(f"en iyi indüksiyon başlığı {duz[0][1]}.{duz[0][2]}", [ilk5[0]]),
                     ("en iyi 5 indüksiyon başlığı", ilk5),
                     (f"önceki-token başlığı {onc_duz[0][1]}.{onc_duz[0][2]}", [(onc_duz[0][1], onc_duz[0][2])]),
                     ("5 rastgele zayıf başlık (puan<0,05)", kontrol_baslik),
                     ("L0'ın 12 başlığı", [(0, h) for h in range(H)])]:
        s, o = ablate(kume, "sıfır"), ablate(kume, "ortalama")
        sonuc[ad] = (s, o)
        print(f"{ad:<34}{s:>8.3f}{o:>10.3f}")
    print("kontrol başlıkları:", ", ".join(f"{a}.{b}" for a, b in kontrol_baslik))

    # doğal metinde bağlam içi öğrenme puanı (paper: 500. token kaybı - 50. token kaybı)
    metin = VERI.read_text(encoding="utf-8")
    ids = torch.tensor(model.tokenizer.encode(metin))
    pen = 511
    n_pencere = min(96, len(ids) // pen)
    bos = model.tokenizer.bos_token_id
    pencereler = torch.stack([torch.cat([torch.tensor([bos]), ids[i * pen:(i + 1) * pen]]) for i in range(n_pencere)]).to(DEV)
    print(f"\nTinyShakespeare GPT-2 token'ı: {len(ids)}; {n_pencere} pencere × 512 token (BOS + 511)")
    idx500, idx50 = torch.arange(495, 506, device=DEV), torch.arange(45, 56, device=DEV)

    def icl(kancalar):
        topla = {500: 0.0, 50: 0.0, "500m": 0.0, "50m": 0.0}
        for i in range(0, n_pencere, 6):
            x = pencereler[i:i + 6]
            lg = model.run_with_hooks(x, fwd_hooks=kancalar) if kancalar else model(x)
            for ad, ix in (("500", idx500), ("50", idx50)):
                lp = lg[:, ix - 1].float().log_softmax(-1)
                ce = -lp.gather(2, x[:, ix][:, :, None])[..., 0]     # (b, 11)
                topla["500m" if ad == "500" else "50m"] += ce.mean(1).sum().item()
                topla[int(ad)] += ce[:, 5].sum().item()
        return {k: v / n_pencere for k, v in topla.items()}

    # ortalama ablation için başlık başına pozisyon-başına ortalama z
    yakala = {}
    ilgili = sorted(set(ilk5 + kontrol_baslik))

    def kancaci(l, h):
        def k(act, hook=None):
            yakala.setdefault((l, h), []).append(act[:, :, h].detach().clone())
            return act
        return k
    kan = [(f"blocks.{l}.attn.hook_z", kancaci(l, h)) for l, h in ilgili]
    for i in range(0, n_pencere, 6):
        model.run_with_hooks(pencereler[i:i + 6], fwd_hooks=kan)
    ort_z = {k: torch.cat(v).mean(0) for k, v in yakala.items()}   # (512, dh)

    def kanc(kume, tip):
        out = []
        for l, h in kume:
            def k(act, hook=None, h=h, l=l):
                act = act.clone()
                act[:, :, h] = 0.0 if tip == "sıfır" else ort_z[(l, h)]
                return act
            out.append((f"blocks.{l}.attn.hook_z", k))
        return out

    t = icl(None)
    print(f"{'koşul':<36}{'L500':>8}{'L50':>8}{'puan(tek)':>11}{'puan(±5)':>10}")
    print(f"{'ablation yok':<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
    icl_s = {"yok": t[500] - t[50], "yok_m": t["500m"] - t["50m"]}
    for ad, kume in [("en iyi 5 indüksiyon, ortalama", ilk5), ("5 rastgele zayıf başlık, ortalama", kontrol_baslik)]:
        t = icl(kanc(kume, "ortalama"))
        print(f"{ad:<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
        icl_s[ad] = t["500m"] - t["50m"]
    t = icl(kanc(ilk5, "sıfır"))
    print(f"{'en iyi 5 indüksiyon, sıfır':<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
    return sonuc


# ---------------------------------------------------------------------------
# Bölüm 8: Süperpozisyon oyuncağı
# ---------------------------------------------------------------------------
def oyuncak(S, n=5, m=2, adim=3000, tohum=0):
    """x ∈ [0,1]^n; her öznitelik 1-S olasılıkla etkin. x̂ = ReLU(W^T W x + b); önem 0,7^i."""
    g = uretec(tohum)
    W = nn.Parameter((torch.randn(m, n, generator=g) * 0.5).to(DEV))
    b = nn.Parameter(torch.zeros(n, device=DEV))
    imp = 0.7 ** torch.arange(n, device=DEV).float()
    opt = torch.optim.AdamW([W, b], lr=5e-3, weight_decay=0.0)
    gen = torch.Generator(device=DEV).manual_seed(tohum + 1)
    for a in range(adim):
        x = torch.rand(2048, n, device=DEV, generator=gen) * (torch.rand(2048, n, device=DEV, generator=gen) > S)
        xh = F.relu((x @ W.T) @ W + b)
        kayip = (imp * (x - xh).pow(2)).sum(-1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
    return W.detach(), b.detach(), kayip.item()


def elle_ornekler():
    """Süperpozisyon (3 öznitelik, 2 boyut) ve SAE (3 sözlük öğesi, 2 boyut) için elle hesaplanan örneklerin kodla doğrulaması."""
    a = torch.tensor([0.0, 2.0, 4.0]) * np.pi / 3                 # 0, 120, 240 derece
    W = torch.stack([a.cos(), a.sin()])                           # (2, 3): sütunlar birim vektör
    G = W.T @ W
    print("W^T W (3 öznitelik, 120 derece aralıklı):")
    print(np.array2string(G.numpy(), precision=3, suppress_small=True))
    for ad, x in [("x = (1, 0, 0)", [1.0, 0, 0]), ("x = (1, 1, 0)", [1.0, 1.0, 0])]:
        x = torch.tensor(x)
        h = W @ x
        xh = F.relu(W.T @ h)
        print(f"{ad}: h = Wx = {np.round(h.double().numpy(), 3).tolist()}; x̂ = ReLU(W^T h) = {np.round(xh.double().numpy(), 3).tolist()}; "
              f"hata² = {((x - xh) ** 2).sum().item():.4f}")
    M = torch.stack([a.cos(), a.sin()], 1)                        # (3, 2): satırlar birim vektör
    for ad, x in [("x = (0,6; 0)", [0.6, 0.0]), ("x = (0,1; 0,9)", [0.1, 0.9])]:
        x = torch.tensor(x)
        c = F.relu(M @ x)
        xh = c @ M
        rec = ((x - xh) ** 2).sum().item()
        l1 = c.abs().sum().item()
        print(f"SAE {ad}: c = {np.round(c.double().numpy(), 4).tolist()}; x̂ = {np.round(xh.double().numpy(), 4).tolist()}; "
              f"yeniden kurma = {rec:.4f}; ||c||_1 = {l1:.4f}; α = 0,1 ile kayıp = {rec + 0.1 * l1:.4f}")


def bolum_superpozisyon():
    baslik("8. Süperpozisyon oyuncağı: 5 öznitelik, 2 boyut")
    elle_ornekler()
    print()
    sonuc = []
    print(f"{'seyreklik S':>12}{'kayıp':>9}{'temsil edilen':>15}{'norm ||W_i||':>40}")
    for S in [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]:
        en_iyi = min((oyuncak(S, tohum=s) for s in range(6)), key=lambda r: r[2])
        W, b, kayip = en_iyi
        norm = W.norm(dim=0).cpu().numpy()
        say = int((norm > 0.5).sum())
        sonuc.append((S, say, norm))
        print(f"{S:>12.2f}{kayip:>9.4f}{say:>15d}   " + "  ".join(f"{x:.2f}" for x in norm))
    W, _, _ = min((oyuncak(0.95, tohum=s) for s in range(6)), key=lambda r: r[2])
    var = (W.norm(dim=0) > 0.5).nonzero()[:, 0]
    Wn = W[:, var] / W[:, var].norm(dim=0, keepdim=True)
    ac = np.degrees(np.arctan2(Wn[1].cpu().numpy(), Wn[0].cpu().numpy())) % 360
    print(f"S = 0,95: temsil edilen {len(var)} özniteliğin yön açıları (derece): {np.sort(np.round(ac, 1)).tolist()}")
    return sonuc


# ---------------------------------------------------------------------------
# Bölüm 9: Seyrek otokodlayıcı (SAE) — Ders 0008'in GPT'si
# ---------------------------------------------------------------------------
class SAE(nn.Module):
    """2309.08600 (1)-(4): c = ReLU(M x + b), x̂ = M^T c; M satırları birim norm; bağlı ağırlık."""

    def __init__(self, d, n, tohum=SEED):
        super().__init__()
        g = uretec(tohum)
        self.W = nn.Parameter(torch.randn(n, d, generator=g))
        self.b = nn.Parameter(torch.zeros(n))

    def M(self):
        return self.W / self.W.norm(dim=1, keepdim=True)

    def kodla(self, x):
        return F.relu(x @ self.M().T + self.b)

    def coz(self, c):
        return c @ self.M()


def sae_egit(x, d_hid, alfa, adim=6000, B=4096, lr=1e-3, tohum=SEED):
    sae = SAE(x.shape[1], d_hid, tohum).to(DEV)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    g = torch.Generator(device=DEV).manual_seed(tohum)
    kayit = []
    for a in range(adim):
        i = torch.randint(0, x.shape[0], (B,), device=DEV, generator=g)
        xb = x[i]
        c = sae.kodla(xb)
        xh = sae.coz(c)
        rec = (xb - xh).pow(2).sum(-1).mean()
        sp = c.abs().sum(-1).mean()
        kayip = rec + alfa * sp
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if a % 500 == 0 or a == adim - 1:
            kayit.append((a, rec.item(), sp.item(), (c > 0).float().sum(-1).mean().item()))
    return sae, kayit


def bolum_sae():
    baslik("9. Seyrek otokodlayıcı (SAE): Ders 0008'in GPT'sinin artık akışında")
    g8 = import_module("0008_gpt")
    gpt = g8.yukle(aygit=DEV)
    gpt.eval()
    tok = g8.tokenizer_yukle()
    egit = np.fromfile(CIKTI / "0008_egitim.bin", dtype=np.uint16).astype(np.int64)
    dogr = np.fromfile(CIKTI / "0008_dogrulama.bin", dtype=np.uint16).astype(np.int64)
    T = 256
    KAT = 3                                                       # kayit[3] = 3. bloktan sonraki artık akış (6 bloktan ortası)
    d = gpt.cfg["d"]

    def pencere(ids):
        n = len(ids) // T
        return torch.from_numpy(ids[:n * T]).view(n, T)

    pe, pd = pencere(egit), pencere(dogr)

    @torch.no_grad()
    def akis(pen):
        cikti = []
        for i in range(0, len(pen), 64):
            kayit = []
            gpt(pen[i:i + 64].to(DEV), akis_kaydi=kayit)
            cikti.append(kayit[KAT].reshape(-1, d))
        return torch.cat(cikti)

    xe, xd = akis(pe), akis(pd)
    ort = xe.mean(0, keepdim=True)
    olcek = (xe - ort).pow(2).sum(-1).mean().sqrt()
    xe_n, xd_n = (xe - ort) / olcek, (xd - ort) / olcek
    print(f"GPT: {gpt.cfg}; artık akış kayit[{KAT}] (blok {KAT} çıkışı), d = {d}")
    print(f"eğitim vektörü {tuple(xe.shape)}, doğrulama {tuple(xd.shape)}; ortalama çıkarıldı, E||x||² = 1 olacak biçimde ölçeklendi (ölçek {olcek.item():.3f})")

    pd_dev = pd.to(DEV)

    @torch.no_grad()
    def ce(kanca=None):
        h = gpt.bloklar[KAT - 1].register_forward_hook(kanca) if kanca else None
        top, say = 0.0, 0
        for i in range(0, len(pd_dev), 64):
            x = pd_dev[i:i + 64]
            lg = gpt(x)
            top += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(), x[:, 1:].reshape(-1), reduction="sum").item()
            say += x[:, 1:].numel()
        if h:
            h.remove()
        return top / say

    ce_temiz = ce()
    ce_ort = ce(lambda m, gi, ci: ort.view(1, 1, -1).expand_as(ci))
    print(f"doğrulama CE: temiz {ce_temiz:.4f} nat; artık akış ortalama vektörle değişince {ce_ort:.4f}")

    def degerlendir(sae, ad):
        with torch.no_grad():
            c = torch.cat([sae.kodla(xd_n[i:i + 8192]) for i in range(0, len(xd_n), 8192)])
            xh = sae.coz(c)
            mse = (xd_n - xh).pow(2).sum(-1).mean().item()
            l0 = (c > 0).float().sum(-1).mean().item()
            canli = torch.zeros(sae.W.shape[0], dtype=torch.bool, device=DEV)
            for i in range(0, len(xe_n), 16384):
                canli |= (sae.kodla(xe_n[i:i + 16384]) > 0).any(0)
        kanca = lambda m, gi, ci: (sae.coz(sae.kodla(((ci - ort) / olcek))) * olcek + ort)   # noqa: E731
        ce_s = ce(kanca)
        kurtarilan = (ce_ort - ce_s) / (ce_ort - ce_temiz)
        return dict(mse=mse, l0=l0, canli=int(canli.sum()), ce=ce_s, kurt=kurtarilan, c=c)

    n_hid = 4 * d
    print(f"SAE: d_hid = {n_hid} (R = 4), bağlı ağırlık, ReLU, satırları birim norm; 6000 adım, B = 4096, Adam 1e-3")
    print(f"{'α':>8}{'MSE':>9}{'L0':>8}{'canlı':>8}{'CE (SAE)':>10}{'kurtarılan':>12}{'süre':>8}")
    sweep = []
    for alfa in [3e-3, 1e-2, 3e-2, 1e-1]:
        t = time.time()
        sae, kayit = sae_egit(xe_n, n_hid, alfa)
        r = degerlendir(sae, alfa)
        sweep.append((alfa, sae, r, kayit))
        print(f"{alfa:>8.0e}{r['mse']:>9.4f}{r['l0']:>8.1f}{r['canli']:>8d}{r['ce']:>10.4f}{r['kurt']:>12.3f}{time.time() - t:>7.1f}s")
    # seçim kuralı: L0 <= 40 olan, kurtarılan en yüksek
    aday = [s for s in sweep if s[2]["l0"] <= 40] or sweep
    alfa, sae, r, kayit = max(aday, key=lambda s: s[2]["kurt"])
    print(f"seçilen α = {alfa:g} (kural: L0 ≤ 40 olanlar arasında en çok kayıp kurtaran)")
    kontrol("seçilen SAE: kurtarılan CE oranı > 0,5", r["kurt"] > 0.5, f"{r['kurt']:.3f}")
    print("seçilen SAE eğitim izi (adım, MSE, ||c||_1, L0):")
    for a, m, s_, l0 in kayit[::3] + [kayit[-1]]:
        print(f"  {a:>5d}  {m:.4f}  {s_:.3f}  {l0:.1f}")
    kontrol("satır normları 1", abs(sae.M().norm(dim=1) - 1).max().item() < 1e-5)

    # öznitelik yorumu
    c = r["c"]                                                    # (N, n_hid)
    ids = dogr[:len(c)]
    sikl = (c > 0).float().mean(0)
    maks = c.max(0).values
    canli = (sikl * len(c) >= 20).nonzero()[:, 0]
    print(f"doğrulamada ≥ 20 kez etkin öznitelik sayısı: {len(canli)} / {n_hid}")

    def saflik(a, k=20):
        """En büyük k etkinliğin en sık token'ının payı (token saflığı)."""
        v, i = a.topk(k, dim=0)
        out = []
        for j in range(a.shape[1]):
            t = np.bincount(ids[i[:, j].cpu().numpy()])
            out.append(t.max() / k)
        return np.array(out)

    sf = saflik(c[:, canli])
    nor = xd_n                                                    # standart taban: 384 nöron (pozitif uç)
    sn = saflik(nor)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=uretec(SEED)).to(DEV))
    sr = saflik(nor @ Q)
    print(f"token saflığı (en büyük 20 etkinlikte en sık token payı), ortalama: SAE öznitelikleri {sf.mean():.3f}; "
          f"standart taban (nöron) {sn.mean():.3f}; rastgele dönmüş taban {sr.mean():.3f}")
    print(f"saflığı ≥ 0,5 olan birim payı: SAE {np.mean(sf >= 0.5):.3f}; nöron {np.mean(sn >= 0.5):.3f}; rastgele {np.mean(sr >= 0.5):.3f}")

    # en güçlü öznitelikler: etkin sayısı ≥ 20 olanlar arasında en büyük maksimum etkinlik
    sira = canli[torch.argsort(-maks[canli])][:8]
    print("\nen güçlü 8 öznitelik (doğrulamadaki en büyük etkinliğe göre; ≥ 20 kez etkin):")
    for j in sira.tolist():
        v, i = c[:, j].topk(5)
        sayac = np.bincount(ids[c[:, j].topk(20).indices.cpu().numpy()])
        en = int(sayac.argmax())
        print(f"öznitelik {j}: maks {maks[j].item():.3f}, etkin payı {sikl[j].item():.4f}, "
              f"top-20'de en sık token {tok.decode([en])!r} ({sayac.max()}/20)")
        for val, p in zip(v.tolist(), i.tolist()):
            on = tok.decode(ids[max(0, p - 5):p].tolist())
            tk = tok.decode([int(ids[p])])
            son = tok.decode(ids[p + 1:p + 3].tolist())
            print(f"    {val:.3f}  {on!r} [{tk!r}] {son!r}")
    # bağlama duyarlı öznitelikler: token saflığı düşük, ama güçlü
    sfull = np.zeros(n_hid)
    sfull[canli.cpu().numpy()] = sf
    dusuk = [j for j in torch.argsort(-maks).tolist() if sfull[j] > 0 and sfull[j] <= 0.35 and sikl[j] * len(c) >= 20][:4]
    print(f"\ntoken saflığı ≤ 0,35 olan öznitelikler: {int(((sf <= 0.35)).sum())} / {len(sf)}; en güçlü 4'ü:")
    for j in dusuk:
        v, i = c[:, j].topk(5)
        print(f"öznitelik {j}: maks {maks[j].item():.3f}, etkin payı {sikl[j].item():.4f}, token saflığı {sfull[j]:.2f}")
        for val, p in zip(v.tolist(), i.tolist()):
            on = tok.decode(ids[max(0, p - 5):p].tolist())
            tk = tok.decode([int(ids[p])])
            son = tok.decode(ids[p + 1:p + 3].tolist())
            print(f"    {val:.3f}  {on!r} [{tk!r}] {son!r}")
    return sweep, (alfa, sae, r), (sf, sn, sr)


# ---------------------------------------------------------------------------
# Çizim
# ---------------------------------------------------------------------------
def ciz(lens, ind, harita, dla, sweep, oyun, saf):
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    stil = ["tab:blue", "tab:orange"]
    for (istem, hedef, p, s), c in zip(lens, stil):
        ax[0].plot(range(len(p)), p, "o-", color=c, label=f"{istem[:22]}… → {hedef.strip()}")
        ax[1].plot(range(len(s)), s, "o-", color=c)
    ax[0].set_xlabel("artık akış durumu (0 = gömme+konum, k = blok k-1 çıkışı)")
    ax[0].set_ylabel("p(hedef)")
    ax[0].legend(fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("artık akış durumu")
    ax[1].set_ylabel("hedefin sırası (1 = en olası)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_logit_mercegi.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, m, bas, cm in [(ax[0], ind, "indüksiyon puanı", "viridis"), (ax[1], harita, "yamama etkisi (0-1)", "viridis"),
                          (ax[2], dla, "IOI: DLA (logit farkı)", "RdBu_r")]:
        vm = np.abs(m).max() if cm == "RdBu_r" else None
        im = a.imshow(m, cmap=cm, vmin=-vm if vm else None, vmax=vm, origin="lower", aspect="auto")
        a.set_xlabel("başlık")
        a.set_ylabel("katman")
        a.set_title(bas)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_devre_haritasi.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].plot([o[0] for o in oyun], [o[1] for o in oyun], "o-")
    ax[0].set_xlabel("seyreklik S")
    ax[0].set_ylabel("temsil edilen öznitelik (2 boyutta, 5 öznitelikten)")
    ax[0].set_title("oyuncak süperpozisyon")
    ax[1].plot([s[2]["l0"] for s in sweep], [s[2]["kurt"] for s in sweep], "o-")
    for s in sweep:
        ax[1].annotate(f"α={s[0]:g}", (s[2]["l0"], s[2]["kurt"]), fontsize=7)
    ax[1].set_xlabel("L0 (etkin öznitelik sayısı)")
    ax[1].set_ylabel("kurtarılan CE oranı")
    ax[1].set_title("SAE: seyreklik ve sadakat")
    sf, sn, sr = saf
    ax[2].hist([sf, sn, sr], bins=np.linspace(0, 1, 11), label=["SAE özniteliği", "nöron", "rastgele taban"])
    ax[2].set_xlabel("token saflığı")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_sae.png", dpi=130)
    plt.close(fig)


def main():
    import transformers
    import transformer_lens
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__} | "
          f"transformer_lens {getattr(transformer_lens, '__version__', '?')} | aygıt {torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'}")
    model = gpt2_yukle()
    c = model.cfg
    print(f"GPT-2 small: {c.n_layers} katman, {c.n_heads} başlık, d = {c.d_model}, d_baş = {c.d_head}, "
          f"normalleştirme {c.normalization_type}")
    with torch.no_grad():
        bolum_ayrisma(model)
        lens = bolum_logit_mercegi(model)
        dla = bolum_dla(model)
        ind, onc, duz, onc_duz = bolum_induksiyon(model)
        bolum_devre(model, ind, onc, duz, onc_duz)
        harita = bolum_yamama(model, duz)
        bolum_ablation(model, ind, duz, onc_duz)
    del model
    torch.cuda.empty_cache()
    oyun = bolum_superpozisyon()
    sweep, secim, saf = bolum_sae()
    ciz(lens, ind, harita, dla, sweep, oyun, saf)
    zirve = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0
    baslik("Özet")
    print(f"tepe GPU belleği {zirve:.2f} GB; toplam süre {time.time() - T0:.0f} s")
    kontrol("tepe GPU belleği < 6 GB", zirve < 6.0, f"{zirve:.2f} GB")


if __name__ == "__main__":
    main()
