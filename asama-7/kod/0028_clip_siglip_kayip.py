"""Ders 0028 — CLIP ve SigLIP kayıpları.

İki kaybı sıfırdan yazar, gradyanlarını elle türetilen formülle ve sonlu farkla denetler,
parçalı (chunked) sigmoid kaybını tam kayıpla karşılaştırır, B = 32..4096 için bellek ve süre ölçer.

Çalıştırma (depo kökünden; GPU kilidi ve bellek kapısıyla):
    asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py ^
        asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0028_clip_siglip_kayip.py
Çıktı: kod/cikti/0028_cikti.txt, 0028_bellek_sure.png, 0028_sapma.png. Tohum sabit. Bir dakikadan kısa.
"""
import math
import platform
import sys
from pathlib import Path

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
_dosya = open(CIKTI / "0028_cikti.txt", "w", encoding="utf-8")


def yaz(*a):
    """Hem konsola hem 0028_cikti.txt'ye yazar."""
    s = " ".join(str(x) for x in a)
    print(s)
    _dosya.write(s + "\n")
    _dosya.flush()


def baslik(s):
    yaz(f"\n=== {s} ===")


def esik(ad, deger, sinir):
    """Doğrulamanın sonucunu ve eşiğini yazar; eşik aşılırsa betik durur."""
    durum = "GEÇTİ" if deger < sinir else "KALDI"
    yaz(f"{ad}: {deger:.2e} (eşik {sinir:.0e}) {durum}")
    assert deger < sinir, ad


# ================================================================ kayıplar
def clip_kaybi(x, y, t_us):
    """Simetrik kontrastif kayıp (CLIP Şekil 3; SigLIP §3.1).
    x, y: (B, d) ham gömmeler; t_us = t' (t = e^{t'}, logit ölçeği)."""
    x = F.normalize(x, dim=-1)                         # L2 normalizasyon: ||x_i|| = 1
    y = F.normalize(y, dim=-1)
    logit = t_us.exp() * (x @ y.T)                     # (B, B): logit_ij = t x_i^T y_j
    etiket = torch.arange(x.shape[0], device=x.device)  # doğru eş köşegende
    L_I = F.cross_entropy(logit, etiket)               # satır softmax'ı: görüntü -> metin
    L_T = F.cross_entropy(logit.T, etiket)             # sütun softmax'ı: metin -> görüntü
    return (L_I + L_T) / 2


def siglip_kaybi(x, y, t_us, b):
    """Sigmoid kaybı (SigLIP Algoritma 1): -(1/B) sum_ij ln sigma(z_ij (t x_i^T y_j + b))."""
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    B = x.shape[0]
    logit = t_us.exp() * (x @ y.T) + b
    z = 2 * torch.eye(B, device=x.device, dtype=x.dtype) - 1   # köşegen +1, geri kalan -1
    return -F.logsigmoid(z * logit).sum() / B


class SigmoidParcali(torch.autograd.Function):
    """Parçalı sigmoid kaybı. Girdiler zaten normalize. Bellekte bir anda yalnız (p x p) blok durur.
    Geri geçiş, ileri geçişte saklanmayan blokları yeniden hesaplar (Bölüm 10'daki gradyan)."""

    @staticmethod
    def forward(ctx, xn, yn, t_us, b, p):
        B = xn.shape[0]
        D = B // p                                     # "cihaz" sayısı; her cihazda p çift
        t = t_us.exp()
        toplam = xn.new_zeros(())
        for k in range(D):                             # A: her cihaz k (yerel görüntüler)
            xk = xn[k * p:(k + 1) * p]
            for adim in range(D):                      # B: metinler halka boyunca kayar
                j = (k + adim) % D
                logit = t * (xk @ yn[j * p:(j + 1) * p].T) + b
                if adim == 0:                          # yerel blok: köşegen pozitif
                    z = 2 * torch.eye(p, device=xn.device, dtype=xn.dtype) - 1
                else:                                  # komşu blok: hepsi negatif
                    z = -torch.ones_like(logit)
                toplam = toplam - F.logsigmoid(z * logit).sum()   # C: blok kaybı
        ctx.save_for_backward(xn, yn, t_us, b)
        ctx.p = p
        return toplam / B

    @staticmethod
    def backward(ctx, g):
        xn, yn, t_us, b = ctx.saved_tensors
        p = ctx.p
        B = xn.shape[0]
        D = B // p
        t = t_us.exp()
        dx = torch.zeros_like(xn)
        dy = torch.zeros_like(yn)
        dt_us = xn.new_zeros(())
        db = xn.new_zeros(())
        for k in range(D):
            xk = xn[k * p:(k + 1) * p]
            for adim in range(D):
                j = (k + adim) % D
                yj = yn[j * p:(j + 1) * p]
                s = xk @ yj.T
                hedef = torch.eye(p, device=xn.device, dtype=xn.dtype) if adim == 0 \
                    else torch.zeros(p, p, device=xn.device, dtype=xn.dtype)
                G = (torch.sigmoid(t * s + b) - hedef) / B     # dL/dlogit = (sigma - y01)/B
                dx[k * p:(k + 1) * p] += t * (G @ yj)          # dL/dx_i = t sum_j G_ij y_j
                dy[j * p:(j + 1) * p] += t * (G.T @ xk)        # dL/dy_j = t sum_i G_ij x_i
                dt_us += t * (G * s).sum()                      # dL/dt' = t sum G_ij s_ij
                db += G.sum()                                   # dL/db = sum G_ij
        return g * dx, g * dy, g * dt_us, g * db, None


def siglip_parcali(x, y, t_us, b, p):
    return SigmoidParcali.apply(F.normalize(x, dim=-1), F.normalize(y, dim=-1), t_us, b, p)


def sayisal_gradyan(f, girdiler, h=1e-6):
    """Merkezi sonlu fark: (f(θ+h) - f(θ-h)) / 2h, her eleman için."""
    sonuc = []
    for g in girdiler:
        gr = torch.zeros_like(g)
        duz = g.data.view(-1)
        for i in range(duz.numel()):
            eski = duz[i].item()
            duz[i] = eski + h
            fa = f().item()
            duz[i] = eski - h
            fe = f().item()
            duz[i] = eski
            gr.view(-1)[i] = (fa - fe) / (2 * h)
        sonuc.append(gr)
    return sonuc


def main():
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    yaz(f"Python {platform.python_version()}, torch {torch.__version__}, "
        f"aygıt {torch.cuda.get_device_name(0) if cihaz == 'cuda' else 'cpu'}")
    f64 = torch.float64

    # ------------------------------------------------------------ 1. elle örnek
    baslik("1. Elle örnek: B = 3, d = 2")
    X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=f64)
    Y = torch.tensor([[0.8, 0.6], [0.0, 1.0], [0.6, 0.8]], dtype=f64)
    S = X @ Y.T
    yaz("S = X Y^T =\n", S.numpy().round(4))
    t = 2.0
    lg = t * S
    P = lg.softmax(dim=1)                    # satır softmax'ı
    Q = lg.softmax(dim=0)                    # sütun softmax'ı
    yaz("satır softmax P =\n", P.numpy().round(4))
    yaz("sütun softmax Q =\n", Q.numpy().round(4))
    L_I = -P.diagonal().log()
    L_T = -Q.diagonal().log()
    yaz("satır kayıpları  -ln P_ii =", L_I.numpy().round(4), " ortalama", round(L_I.mean().item(), 4))
    yaz("sütun kayıpları  -ln Q_ii =", L_T.numpy().round(4), " ortalama", round(L_T.mean().item(), 4))
    L_clip = (L_I.mean() + L_T.mean()) / 2
    t_us = torch.tensor(math.log(t), dtype=f64)
    yaz(f"CLIP kaybı (elle) = {L_clip.item():.4f}; clip_kaybi = {clip_kaybi(X, Y, t_us).item():.4f}; "
        f"ln 3 = {math.log(3):.4f}")
    esik("elle CLIP ile clip_kaybi farkı", abs(L_clip - clip_kaybi(X, Y, t_us)).item(), 1e-12)
    G = (P - torch.eye(3, dtype=f64) + Q - torch.eye(3, dtype=f64)) / (2 * 3)
    yaz("dL/dlogit = (P - I + Q - I)/(2B) =\n", G.numpy().round(4))
    yaz(f"dL/dt' = t sum G*S = {(t * (G * S).sum()).item():.4f}")

    ts, bs = 10.0, -7.0
    lg2 = ts * S + bs
    z = 2 * torch.eye(3, dtype=f64) - 1
    Lij = -F.logsigmoid(z * lg2)
    yaz(f"SigLIP logit = {ts} S + ({bs}) =\n", lg2.numpy().round(4))
    yaz("L_ij = -ln sigma(z_ij logit_ij) =\n", Lij.numpy().round(4))
    L_sig = Lij.sum() / 3
    yaz(f"SigLIP kaybı (elle) = {L_sig.item():.4f}; siglip_kaybi = "
        f"{siglip_kaybi(X, Y, torch.tensor(math.log(ts), dtype=f64), torch.tensor(bs, dtype=f64)).item():.4f}")
    esik("elle SigLIP ile siglip_kaybi farkı",
         abs(L_sig - siglip_kaybi(X, Y, torch.tensor(math.log(ts), dtype=f64), torch.tensor(bs, dtype=f64))).item(),
         1e-12)

    # ------------------------------------------------------------ 2. gradyan denetimi
    baslik("2. Gradyan: türetilen formül, autograd ve sonlu fark (float64)")
    B, d = 8, 6
    xr = torch.randn(B, d, dtype=f64, requires_grad=True)
    yr = torch.randn(B, d, dtype=f64, requires_grad=True)
    tu = torch.tensor(math.log(1 / 0.07), dtype=f64, requires_grad=True)
    bb = torch.tensor(-10.0, dtype=f64, requires_grad=True)

    # 2a. CLIP: elle türetilen gradyan
    L = clip_kaybi(xr, yr, tu)
    gx, gy, gt = torch.autograd.grad(L, (xr, yr, tu))
    with torch.no_grad():
        xn, yn = F.normalize(xr, dim=-1), F.normalize(yr, dim=-1)
        Sm = xn @ yn.T
        T = tu.exp()
        Gm = ((T * Sm).softmax(1) - torch.eye(B, dtype=f64) + (T * Sm).softmax(0) - torch.eye(B, dtype=f64)) / (2 * B)
        gxn = T * Gm @ yn                                            # dL/dx_hat
        gyn = T * Gm.T @ xn
        nx = xr.norm(dim=-1, keepdim=True)
        gx_el = (gxn - (gxn * xn).sum(-1, keepdim=True) * xn) / nx   # (I - x̂x̂ᵀ)/||x|| dL/dx̂
        ny = yr.norm(dim=-1, keepdim=True)
        gy_el = (gyn - (gyn * yn).sum(-1, keepdim=True) * yn) / ny
        gt_el = T * (Gm * Sm).sum()
    hata = max((gx - gx_el).abs().max(), (gy - gy_el).abs().max(), (gt - gt_el).abs())
    esik("CLIP: elle türetilen gradyan - autograd", hata.item(), 1e-12)
    sx, sy, st = sayisal_gradyan(lambda: clip_kaybi(xr, yr, tu), [xr, yr, tu])
    hata = max((gx - sx).abs().max(), (gy - sy).abs().max(), (gt - st).abs())
    esik("CLIP: sonlu fark - autograd", hata.item(), 1e-8)

    # 2b. SigLIP
    L = siglip_kaybi(xr, yr, tu, bb)
    gx, gy, gt, gb = torch.autograd.grad(L, (xr, yr, tu, bb))
    with torch.no_grad():
        Gs = (torch.sigmoid(T * Sm + bb) - torch.eye(B, dtype=f64)) / B
        gxn = T * Gs @ yn
        gx_el = (gxn - (gxn * xn).sum(-1, keepdim=True) * xn) / nx
        gt_el, gb_el = T * (Gs * Sm).sum(), Gs.sum()
    hata = max((gx - gx_el).abs().max(), (gt - gt_el).abs(), (gb - gb_el).abs())
    esik("SigLIP: elle türetilen gradyan - autograd", hata.item(), 1e-12)
    sx, sy, st, sb = sayisal_gradyan(lambda: siglip_kaybi(xr, yr, tu, bb), [xr, yr, tu, bb])
    hata = max((gx - sx).abs().max(), (gy - sy).abs().max(), (gt - st).abs(), (gb - sb).abs())
    esik("SigLIP: sonlu fark - autograd", hata.item(), 1e-8)
    ok = torch.autograd.gradcheck(lambda a, c, e, f: clip_kaybi(a, c, e), (xr, yr, tu, bb)) and \
        torch.autograd.gradcheck(siglip_kaybi, (xr, yr, tu, bb))
    yaz(f"torch.autograd.gradcheck (iki kayıp): {ok}")
    assert ok

    # ------------------------------------------------------------ 3. ln B ve logit ölçeği
    baslik("3. Rastgele başlangıçta kayıp = ln B; logit ölçeğinin alt sınırı")
    for B in (32, 1024, 4096):
        e = torch.zeros(B, 4, dtype=f64)
        e[:, 0] = 1.0                       # bütün gömmeler aynı: S_ij = 1, hepsi eşit
        yaz(f"B = {B:6d}: S hepsi eşitken CLIP kaybı = {clip_kaybi(e, e, tu).item():.4f}, "
            f"ln B = {math.log(B):.4f}")
    B = 32768
    for t in (1.0, 1 / 0.07, 100.0):
        alt = math.log1p((B - 1) * math.exp(-2 * t))
        yaz(f"B = {B}, t = {t:7.3f}: satır kaybının alt sınırı ln(1 + (B-1) e^(-2t)) = {alt:.3e}")
    # t' tek başına eğitilirse: köşegen satır/sütun en büyüğü iken dL/dt' < 0, t sınıra dayanır
    torch.manual_seed(1)
    B = 64
    x0 = torch.randn(B, 32, dtype=f64)
    y0 = x0 + 0.3 * torch.randn(B, 32, dtype=f64)    # eşler birbirine yakın
    tu2 = torch.tensor(math.log(1 / 0.07), dtype=f64, requires_grad=True)
    Sm = F.normalize(x0, dim=-1) @ F.normalize(y0, dim=-1).T
    yaz(f"köşegen her satırın en büyüğü mü: {bool((Sm.argmax(1) == torch.arange(B)).all())}, "
        f"her sütunun: {bool((Sm.argmax(0) == torch.arange(B)).all())}")
    opt = torch.optim.Adam([tu2], lr=0.05)
    for adim in range(301):
        L = clip_kaybi(x0, y0, tu2)
        opt.zero_grad()
        L.backward()
        if adim in (0, 50, 100, 200, 300):
            yaz(f"adım {adim:3d}: t = {tu2.exp().item():7.3f}, kayıp = {L.item():.5f}, "
                f"dL/dt' = {tu2.grad.item():+.5f}")
        opt.step()
        with torch.no_grad():
            tu2.clamp_(max=math.log(100.0))           # CLIP: logitler 100'den fazla ölçeklenmez

    # ------------------------------------------------------------ 4. sapma b
    baslik("4. SigLIP sapması: başlangıç kaybı ve dL/db (S = 0 varsayımı, t = 10)")
    for B in (16, 1024, 16384):
        for b0 in (0.0, -10.0):
            # S = 0: pozitif terim -ln σ(b), negatif terim -ln σ(-b) = ln(1+e^b)
            L0 = (B * -F.logsigmoid(torch.tensor(b0, dtype=f64)) +
                  (B * B - B) * -F.logsigmoid(torch.tensor(-b0, dtype=f64))) / B
            gb0 = B * torch.sigmoid(torch.tensor(b0, dtype=f64)) - 1      # dL/db = Bσ(b) - 1
            yaz(f"B = {B:5d}, b = {b0:5.1f}: kayıp = {L0.item():12.4f}, dL/db = {gb0.item():+12.4f}")
        yaz(f"         en iyi sabit b* = -ln(B-1) = {-math.log(B - 1):.4f}")
    # rastgele gömmelerde (S ≈ 0 değil) b* ile -ln(B-1) karşılaştırması: kayıp b'nin konveks fonksiyonu
    torch.manual_seed(2)
    B = 1024
    xr = torch.randn(B, 512, dtype=f64)
    yr = torch.randn(B, 512, dtype=f64)
    tu10 = torch.tensor(math.log(10.0), dtype=f64)
    bler = torch.linspace(-14, 0, 281, dtype=f64)
    kayiplar = torch.stack([siglip_kaybi(xr, yr, tu10, bv) for bv in bler])
    b_en = bler[kayiplar.argmin()].item()
    # -ln(B-1) yalnız S = 0 için tam doğrudur. S dağılırsa E[σ(tS+b)] > σ(b) (σ, b<0'da konveks),
    # en iyi b biraz aşağı kayar. Doğru karşılaştırma: aynı S için dL/db = 0 kökü (ikiye bölme).
    Sr = F.normalize(xr, dim=-1) @ F.normalize(yr, dim=-1).T
    z_ = Sr * 10.0
    kose = torch.eye(B, dtype=torch.bool)

    def dLdb(bv):
        return (torch.sigmoid(z_ + bv)[~kose].sum() - torch.sigmoid(-(z_ + bv))[kose].sum()) / B

    lo, hi = -14.0, 0.0
    for _ in range(80):
        orta = (lo + hi) / 2
        lo, hi = (orta, hi) if dLdb(orta) < 0 else (lo, orta)
    b_kok = (lo + hi) / 2
    yaz(f"rastgele gömme, B = {B}, d = 512, t = 10: ızgarada en iyi b = {b_en:.2f}, "
        f"dL/db = 0 kökü = {b_kok:.3f}, S = 0 kuramı -ln(B-1) = {-math.log(B - 1):.3f}")
    yaz(f"S dağılımı kökü {b_kok + math.log(B - 1):+.3f} kaydırır (t·std(S) = {z_.std().item():.3f})")
    esik("|b_ızgara - b_kök|", abs(b_en - b_kok), 0.5 * (bler[1] - bler[0]).item() + 1e-9)
    assert b_kok < -math.log(B - 1)                  # Jensen: kayma aşağı yönde
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for Bv, renk in ((64, "C0"), (1024, "C1"), (16384, "C2")):
        L0 = (-F.logsigmoid(bler) + (Bv - 1) * -F.logsigmoid(-bler))     # S = 0 için kayıp(b)
        ax.plot(bler.numpy(), L0.numpy(), color=renk, label=f"B = {Bv}")
        ax.axvline(-math.log(Bv - 1), color=renk, ls=":", lw=1)
    ax.axvline(-10, color="k", lw=1)
    ax.text(-9.9, 2.0, "b = -10", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("sapma b")
    ax.set_ylabel("başlangıç kaybı (S = 0)")
    ax.set_title("Sigmoid kaybı ve sapma; noktalı çizgi: -ln(B-1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_sapma.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------ 5. parçalı = tam
    baslik("5. Parçalı sigmoid kaybı ile tam kaybın eşitliği")
    torch.manual_seed(3)
    for dt, cih, B, p, sinir in ((f64, "cpu", 24, 4, 1e-12), (torch.float32, cihaz, 1024, 128, 1e-5)):
        xr = torch.randn(B, 64, dtype=dt, device=cih, requires_grad=True)
        yr = torch.randn(B, 64, dtype=dt, device=cih, requires_grad=True)
        tu = torch.tensor(math.log(10.0), dtype=dt, device=cih, requires_grad=True)
        bb = torch.tensor(-10.0, dtype=dt, device=cih, requires_grad=True)
        Lt = siglip_kaybi(xr, yr, tu, bb)
        gt_ = torch.autograd.grad(Lt, (xr, yr, tu, bb))
        Lp = siglip_parcali(xr, yr, tu, bb, p)
        gp_ = torch.autograd.grad(Lp, (xr, yr, tu, bb))
        yaz(f"{str(dt)[6:]}, B = {B}, parça p = {p} (D = {B // p}): tam = {Lt.item():.10f}, "
            f"parçalı = {Lp.item():.10f}")
        esik("  |kayıp farkı| / kayıp", (abs(Lt - Lp) / Lt).item(), sinir)
        esik("  en büyük gradyan farkı / en büyük gradyan",
             max(((a - c).abs().max() / a.abs().max()).item() for a, c in zip(gt_, gp_)), sinir * 10)
    B, p = 24, 4
    xr = torch.randn(B, 5, dtype=f64, requires_grad=True)
    yr = torch.randn(B, 5, dtype=f64, requires_grad=True)
    tu = torch.tensor(1.0, dtype=f64, requires_grad=True)
    bb = torch.tensor(-2.0, dtype=f64, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda a, c, e, f: siglip_parcali(a, c, e, f, p), (xr, yr, tu, bb))
    yaz(f"parçalı kaybın elle yazılan geri geçişi, gradcheck: {ok}")
    assert ok

    # ------------------------------------------------------------ 6. dağıtık hesap
    baslik("6. Dağıtık eğitim: cihaz başına iletişim ve logit belleği (hesap)")
    B, d, D = 32768, 512, 256
    b_ = B // D
    clip_ilet = 2 * (D - 1) * b_ * d * 2                # iki all-gather, fp16 (2 bayt)
    sig_ilet = (D - 1) * b_ * d * 2                     # D-1 halka kaydırma, yalnız metin gömmeleri
    yaz(f"B = {B}, d = {d}, D = {D} cihaz, cihaz başına b = {b_}")
    yaz(f"CLIP   : alınan gömme = 2(D-1)bd·2 bayt = {clip_ilet:,} B; logit bloğu b×B·4 = {b_ * B * 4:,} B")
    yaz(f"SigLIP : alınan gömme =  (D-1)bd·2 bayt = {sig_ilet:,} B; logit bloğu b×b·4 = {b_ * b_ * 4:,} B")
    yaz(f"Tek cihazda tam B×B fp32 matris: {B * B * 4:,} B")

    # ------------------------------------------------------------ 7. bellek ve süre
    baslik("7. Bellek ve süre (fp32, d = 512, ileri + geri, GPU)")
    if cihaz != "cuda":
        yaz("GPU yok; ölçüm atlandı.")
        return
    d = 512
    Bler = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    sonuc = {"CLIP": [], "SigLIP": [], "SigLIP parçalı (p=128)": []}

    def olc(fn, B):
        x = torch.randn(B, d, device="cuda", requires_grad=True)
        y = torch.randn(B, d, device="cuda", requires_grad=True)
        tu = torch.tensor(math.log(10.0), device="cuda", requires_grad=True)
        bb = torch.tensor(-10.0, device="cuda", requires_grad=True)
        for _ in range(5):                               # ısınma
            fn(x, y, tu, bb).backward()
        x.grad = y.grad = tu.grad = bb.grad = None
        torch.cuda.synchronize()
        taban = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn(x, y, tu, bb).backward()
        torch.cuda.synchronize()
        tepe = torch.cuda.max_memory_allocated() - taban  # girdiler hariç ek bellek
        x.grad = y.grad = tu.grad = bb.grad = None
        sureler = []
        for _ in range(30):
            bas, son = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            bas.record()
            fn(x, y, tu, bb).backward()
            son.record()
            torch.cuda.synchronize()
            sureler.append(bas.elapsed_time(son))
            x.grad = y.grad = tu.grad = bb.grad = None
        return tepe / 2**20, sorted(sureler)[len(sureler) // 2]

    fonk = {"CLIP": lambda x, y, t, b: clip_kaybi(x, y, t),
            "SigLIP": siglip_kaybi,
            "SigLIP parçalı (p=128)": lambda x, y, t, b: siglip_parcali(x, y, t, b, min(128, x.shape[0]))}
    yaz(f"{'B':>5} | {'CLIP MB':>8} {'ms':>6} | {'SigLIP MB':>9} {'ms':>6} | {'parçalı MB':>10} {'ms':>6}")
    for B in Bler:
        satir = f"{B:5d} |"
        for ad, fn in fonk.items():
            mb, ms = olc(fn, B)
            sonuc[ad].append((mb, ms))
            satir += f" {mb:8.2f} {ms:6.3f} |" if ad == "CLIP" else (
                f" {mb:9.2f} {ms:6.3f} |" if ad == "SigLIP" else f" {mb:10.2f} {ms:6.3f}")
        yaz(satir)
    oran = sonuc["CLIP"][Bler.index(4096)][0] / sonuc["CLIP"][Bler.index(1024)][0]
    yaz(f"CLIP ek belleği, B 1024 -> 4096 (4 kat): {oran:.2f} kat (B² için 16)")
    yaz(f"tepe GPU belleği (bütün betik): {torch.cuda.max_memory_reserved() / 2**30:.3f} GB")

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ad, renk in zip(sonuc, ("C0", "C1", "C2")):
        ax[0].plot(Bler, [m for m, _ in sonuc[ad]], "o-", color=renk, label=ad)
        ax[1].plot(Bler, [s for _, s in sonuc[ad]], "o-", color=renk, label=ad)
    ref = [sonuc["CLIP"][-1][0] * (B / Bler[-1]) ** 2 for B in Bler]
    ax[0].plot(Bler, ref, "k:", lw=1, label="∝ B²")
    for a, yl in zip(ax, ("ek bellek (MB)", "ileri + geri süre (ms, ortanca)")):
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xlabel("batch boyutu B")
        a.set_ylabel(yl)
        a.legend(fontsize=8)
    fig.suptitle("Kayıp hesabının bellek ve süresi (fp32, d = 512, RTX 5070 Ti)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_bellek_sure.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
