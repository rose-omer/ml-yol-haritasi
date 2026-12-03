"""Ders 0014 — FlashAttention: çevrimiçi softmax ve döşeme.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0014_flashattention.py > asama-7\\kod\\cikti\\0014_cikti.txt
İçerik: çevrimiçi softmax (1805.02867 Alg. 3), FlashAttention ileri geçişi (2205.14135 Alg. 1 ve 2; FlashAttention-2 döngü sırası),
yeniden hesaplamalı geri geçiş (logsumexp ile), nedensel blok atlama, HBM erişim sayımı ve RTX 5070 Ti üzerinde ölçüm.
NumPy bölümleri float64; GPU bölümü fp16. Tohum sabit; tek çalıştırma 10 dakikadan kısa. Çekirdek (CUDA/Triton) yazılmaz.
"""
import math
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
AYGIT = "cuda" if torch.cuda.is_available() else "cpu"
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def baslik(s):
    print(f"\n=== {s} ===")


def dogru(ad, kosul, ayrinti=""):
    print(f"{ad}{': ' + ayrinti if ayrinti else ''} {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ------------------------------------------------------------------ standart dikkat (Algoritma 0)
def standart_dikkat(Q, K, V, izin=None):
    """O = softmax(tau Q K^T) V; S ve P (T x T) açıkça oluşur. Döner: O, lse (satır başına logsumexp)."""
    tau = 1.0 / math.sqrt(Q.shape[1])
    S = tau * Q @ K.T
    if izin is not None:
        S = np.where(izin, S, -np.inf)
    m = S.max(axis=1, keepdims=True)
    E = np.exp(S - m)
    l = E.sum(axis=1, keepdims=True)
    return (E / l) @ V, (m + np.log(l))[:, 0]


# ------------------------------------------------------------------ FlashAttention (NumPy, blok blok)
def flash_np(Q, K, V, Br, Bc, izin=None, nedensel=False, sira="fa1", guvenli=True, yeniden_olcek=True):
    """Blok blok ileri geçiş. sira="fa1": dış döngü K/V blokları j, iç döngü Q blokları i (2205.14135 Alg. 1/2).
    sira="fa2": dış döngü Q blokları, iç döngü K/V blokları; ölçeksiz O~ ve son bölme (2307.08691 Alg. 1).
    Döner: O, lse, istatistik (hesaplanan/atlanan blok, HBM'den okunan/yazılan eleman)."""
    T, d = Q.shape
    tau = 1.0 / math.sqrt(d)
    Tr, Tc = math.ceil(T / Br), math.ceil(T / Bc)
    O = np.zeros((T, d))
    l = np.zeros(T)
    m = np.full(T, -np.inf)
    ist = {"hesaplanan": 0, "atlanan": 0, "okunan": 0, "yazilan": 0}

    def engelle(i, j):
        """Blokta hiçbir izinli girdi yoksa True (nedensel: en küçük sütun > en büyük satır)."""
        r0, r1 = i * Br, min((i + 1) * Br, T) - 1
        c0 = j * Bc
        if nedensel and c0 > r1:
            return True
        if izin is not None and not izin[r0:r1 + 1, c0:min((j + 1) * Bc, T)].any():
            return True
        return False

    def blok_skor(i, j):
        ri, ci = slice(i * Br, min((i + 1) * Br, T)), slice(j * Bc, min((j + 1) * Bc, T))
        S = tau * Q[ri] @ K[ci].T
        if nedensel:
            r = np.arange(ri.start, ri.stop)[:, None]
            c = np.arange(ci.start, ci.stop)[None, :]
            S = np.where(c <= r, S, -np.inf)
        if izin is not None:
            S = np.where(izin[ri, ci], S, -np.inf)
        return ri, ci, S

    def guncelle(ri, S, Vj, Oi, li, mi):
        """Algoritma 1 satır 10-12 (FA1: her adımda normalleşmiş O)."""
        mt = S.max(axis=1)
        mt_k = np.where(np.isfinite(mt), mt, 0.0) if guvenli else mt
        Pt = np.exp(S - mt_k[:, None])
        lt = Pt.sum(axis=1)
        m_yeni = np.maximum(mi, mt)
        m_yeni_k = np.where(np.isfinite(m_yeni), m_yeni, 0.0) if guvenli else m_yeni
        a = np.exp(mi - m_yeni_k)                    # e^{m_eski - m_yeni}
        b = np.exp(mt_k - m_yeni_k)                  # e^{m~ - m_yeni}
        l_yeni = a * li + b * lt
        if yeniden_olcek:
            O_yeni = ((li * a)[:, None] * Oi + b[:, None] * (Pt @ Vj)) / np.where(l_yeni == 0, 1, l_yeni)[:, None]
        else:                                        # hata gösterimi: eski çıktı e^{m_eski-m_yeni} ile ölçeklenmez
            O_yeni = (li[:, None] * Oi + b[:, None] * (Pt @ Vj)) / np.where(l_yeni == 0, 1, l_yeni)[:, None]
        return O_yeni, l_yeni, m_yeni

    if sira == "fa1":
        for j in range(Tc):
            Vj = V[j * Bc:(j + 1) * Bc]
            ist["okunan"] += 2 * Vj.shape[0] * d                       # K_j, V_j bir kez
            for i in range(Tr):
                if engelle(i, j):
                    ist["atlanan"] += 1
                    continue
                ist["hesaplanan"] += 1
                ri, ci, S = blok_skor(i, j)
                n = ri.stop - ri.start
                ist["okunan"] += 2 * n * d + 2 * n                     # Q_i, O_i, l_i, m_i
                O[ri], l[ri], m[ri] = guncelle(ri, S, Vj, O[ri], l[ri], m[ri])
                ist["yazilan"] += n * d + 2 * n                        # O_i, l_i, m_i
        ist["okunan"] += 0
        with np.errstate(divide="ignore"):
            lse = m + np.log(l)
        return O, lse, ist

    # FlashAttention-2 sırası: Q_i SRAM'de kalır; O~ ölçeksiz
    lse = np.zeros(T)
    for i in range(Tr):
        ri = slice(i * Br, min((i + 1) * Br, T))
        n = ri.stop - ri.start
        ist["okunan"] += n * d                                         # Q_i bir kez
        Ot = np.zeros((n, d))
        li = np.zeros(n)
        mi = np.full(n, -np.inf)
        for j in range(Tc):
            if engelle(i, j):
                ist["atlanan"] += 1
                continue
            ist["hesaplanan"] += 1
            _, ci, S = blok_skor(i, j)
            ist["okunan"] += 2 * (ci.stop - ci.start) * d              # K_j, V_j
            mt = S.max(axis=1)
            m_yeni = np.maximum(mi, mt)
            m_k = np.where(np.isfinite(m_yeni), m_yeni, 0.0) if guvenli else m_yeni
            a = np.exp(mi - m_k)
            Pt = np.exp(S - m_k[:, None])
            li = a * li + Pt.sum(axis=1)
            Ot = a[:, None] * Ot + Pt @ V[ci]
            mi = m_yeni
        O[ri] = Ot / np.where(li == 0, 1, li)[:, None]                 # son bölme
        with np.errstate(divide="ignore"):
            lse[ri] = mi + np.log(li)                                  # yalnız logsumexp saklanır
        ist["yazilan"] += n * d + n
    return O, lse, ist


# ------------------------------------------------------------------ geri geçiş: yeniden hesaplama (2205.14135 Ek B.2, denklem (3)-(6))
def flash_geri_np(Q, K, V, O, dO, lse, Br, Bc, nedensel=False):
    """O ve lse saklıdır; P blok içinde P_ij = exp(tau q.k - lse_i) ile yeniden kurulur. T x T matris hiç oluşmaz."""
    T, d = Q.shape
    tau = 1.0 / math.sqrt(d)
    dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
    D = (dO * O).sum(axis=1)                                           # D_i = dO_i . O_i  (denklem (4))
    for j in range(math.ceil(T / Bc)):
        cj = slice(j * Bc, min((j + 1) * Bc, T))
        for i in range(math.ceil(T / Br)):
            ri = slice(i * Br, min((i + 1) * Br, T))
            if nedensel and cj.start > ri.stop - 1:
                continue
            S = tau * Q[ri] @ K[cj].T
            if nedensel:
                S = np.where(np.arange(cj.start, cj.stop)[None, :] <= np.arange(ri.start, ri.stop)[:, None], S, -np.inf)
            P = np.exp(S - lse[ri, None])                              # yeniden hesap
            dV[cj] += P.T @ dO[ri]                                     # (3)
            dP = dO[ri] @ V[cj].T
            dS = P * (dP - D[ri, None])                                # dS_ij = P_ij (dP_ij - D_i)
            dQ[ri] += tau * dS @ K[cj]                                 # (5)
            dK[cj] += tau * dS.T @ Q[ri]                               # (6)
    return dQ, dK, dV


# ------------------------------------------------------------------ HBM erişim modeli (2205.14135 Teorem 2)
def hbm_standart(N, d):
    """Algoritma 0: S yaz; S oku, P yaz; P ve V oku, O yaz (eleman sayısı)."""
    return (2 * N * d + N * N) + (N * N + N * N) + (N * N + N * d + N * d)


def hbm_flash(N, d, M):
    """Algoritma 1: B_c = ceil(M/4d), B_r = min(B_c, d); K, V bir kez; her j için Q, O, l, m oku; O, l, m yaz."""
    Bc = math.ceil(M / (4 * d))
    Br = min(Bc, d)
    Tc = math.ceil(N / Bc)
    return 2 * N * d + Tc * (2 * N * d + 2 * N + N * d + 2 * N), Br, Bc, Tc


# ------------------------------------------------------------------ GPU yardımcıları
def standart_gpu(q, k, v, nedensel):
    tau = 1.0 / math.sqrt(q.shape[-1])
    S = (q @ k.transpose(-1, -2)) * tau
    if nedensel:
        T = q.shape[-2]
        S = S.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1), float("-inf"))
    return torch.softmax(S, dim=-1) @ v


def tiled_gpu(q, k, v, nedensel, Br=128, Bc=128):
    """PyTorch düzeyinde döşeme: yalnız bellek davranışını gösterir (çekirdek birleştirmesi yok, Python döngüsü yavaş)."""
    B, H, T, d = q.shape
    tau = 1.0 / math.sqrt(d)
    O = torch.empty_like(q)
    for i0 in range(0, T, Br):
        qi = q[:, :, i0:i0 + Br].float()
        n = qi.shape[2]
        mi = torch.full((B, H, n, 1), float("-inf"), device=q.device)
        li = torch.zeros((B, H, n, 1), device=q.device)
        Oi = torch.zeros((B, H, n, d), device=q.device)
        for j0 in range(0, T, Bc):
            if nedensel and j0 > i0 + n - 1:
                break
            S = (qi @ k[:, :, j0:j0 + Bc].float().transpose(-1, -2)) * tau
            if nedensel:
                r = torch.arange(i0, i0 + n, device=q.device)[:, None]
                c = torch.arange(j0, min(j0 + Bc, T), device=q.device)[None, :]
                S = S.masked_fill(c > r, float("-inf"))
            m_yeni = torch.maximum(mi, S.amax(dim=-1, keepdim=True))
            a = torch.exp(mi - m_yeni)
            P = torch.exp(S - m_yeni)
            li = a * li + P.sum(dim=-1, keepdim=True)
            Oi = a * Oi + P @ v[:, :, j0:j0 + Bc].float()
            mi = m_yeni
        O[:, :, i0:i0 + Br] = (Oi / li).to(q.dtype)
    return O


def sure_ms(fn, tekrar=8, isinma=2):
    for _ in range(isinma):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(tekrar):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        t.append(a.elapsed_time(b))
    return float(np.median(t))


TEPE = [0]


def tepe_mb(fn):
    torch.cuda.synchronize()
    taban = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    TEPE[0] = max(TEPE[0], torch.cuda.max_memory_allocated())
    return (torch.cuda.max_memory_allocated() - taban) / 2**20


# ================================================================== ana akış
def ana():
    t0 = time.time()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    baslik("1. Kurulum")
    ad = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "yok"
    print(f"Python {platform.python_version()}, torch {torch.__version__}, NumPy {np.__version__}, aygıt {ad}")

    # ---------------------------------------------------------------- 2. elle örnek
    baslik("2. Elle örnek: iki blok, dört skor, d=2 (float64)")
    s = np.array([2.0, 1.0, 3.0, 0.0])
    Vh = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [2.0, 4.0]])
    print(f"skorlar s = {s}; V =\n{Vh}")
    p_std = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
    o_std = p_std @ Vh
    print(f"standart: softmax(s) = {p_std}; O = {o_std}")
    m, l, O = -np.inf, 0.0, np.zeros(2)
    for adim, (b0, b1) in enumerate([(0, 2), (2, 4)], 1):
        sb, Vb = s[b0:b1], Vh[b0:b1]
        mt = sb.max()
        Pt = np.exp(sb - mt)
        lt = Pt.sum()
        m_yeni = max(m, mt)
        a = 0.0 if m == -np.inf else np.exp(m - m_yeni)
        b = np.exp(mt - m_yeni)
        l_yeni = a * l + b * lt
        PV = Pt @ Vb
        O = (l * a * O + b * PV) / l_yeni
        print(f"blok {adim}: s={sb}, m~={mt:.4f}, P~={Pt}, l~={lt:.4f}, P~V={PV}")
        print(f"        m_yeni={m_yeni:.4f}, a=e^(m_eski-m_yeni)={a:.4f}, b=e^(m~-m_yeni)={b:.4f}, l_yeni={l_yeni:.4f}, O={O}")
        m, l = m_yeni, l_yeni
    print(f"logsumexp = m + ln l = {m + math.log(l):.4f}; doğrudan ln(sum e^s) = {math.log(np.exp(s).sum()):.4f}")
    dogru("elle örnek: blok blok O = standart O", np.allclose(O, o_std, atol=1e-12), f"fark {np.abs(O - o_std).max():.2e}")

    # ---------------------------------------------------------------- 3. güvenli ve çevrimiçi softmax (skaler)
    baslik("3. Saf, güvenli ve çevrimiçi softmax; taşma")
    x = rng.normal(0, 1, 1000) * 20 + 900                              # büyük girdiler: e^900 float64'te de taşar
    with np.errstate(over="ignore", invalid="ignore"):
        saf = np.exp(x) / np.exp(x).sum()
    guv = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    m, d_ = -np.inf, 0.0
    for xj in x:                                                       # 1805.02867 Algoritma 3, satır 3-6
        m_y = max(m, xj)
        d_ = d_ * (0.0 if m == -np.inf else math.exp(m - m_y)) + math.exp(xj - m_y)
        m = m_y
    cev = np.exp(x - m) / d_
    print(f"V=1000, x ortalama 900: saf softmax nan sayısı {int(np.isnan(saf).sum())}; güvenli toplam {guv.sum():.12f}")
    dogru("çevrimiçi softmax = güvenli softmax", np.allclose(cev, guv, atol=1e-12), f"fark {np.abs(cev - guv).max():.2e}")
    print(f"m_V = {m:.6f} = max x = {x.max():.6f}; d_V = {d_:.6f}; 1 <= d_V <= V: {1 <= d_ <= len(x)}")
    h = torch.tensor([10.0, 11.0, 12.0], dtype=torch.float16)
    print(f"fp16 e^x: x=(10,11,12) -> {torch.exp(h).tolist()} (fp16 en büyük 65504; e^11,09 aşar)")

    # ---------------------------------------------------------------- 4. FlashAttention NumPy: eşitlik
    baslik("4. FlashAttention (NumPy) = standart dikkat, tolerans 1e-6")
    T, d = 100, 16                                                     # T blok boyunun katı değil
    Q, K, V = (rng.normal(size=(T, d)) for _ in range(3))
    O_s, lse_s = standart_dikkat(Q, K, V)
    for sira in ("fa1", "fa2"):
        for Br, Bc in ((16, 32), (7, 13), (100, 100), (1, 1)):
            O_f, lse_f, ist = flash_np(Q, K, V, Br, Bc, sira=sira)
            fark = np.abs(O_f - O_s).max()
            dogru(f"{sira} Br={Br:3d} Bc={Bc:3d} (Tr={math.ceil(T / Br)}, Tc={math.ceil(T / Bc)}) O", fark < 1e-6,
                  f"en büyük fark {fark:.2e}; lse farkı {np.abs(lse_f - lse_s).max():.2e}")
    izin = np.tril(np.ones((T, T), dtype=bool))
    O_s_n, lse_s_n = standart_dikkat(Q, K, V, izin)
    for sira in ("fa1", "fa2"):
        O_f, lse_f, ist = flash_np(Q, K, V, 16, 16, nedensel=True, sira=sira)
        dogru(f"nedensel {sira} Br=Bc=16", np.abs(O_f - O_s_n).max() < 1e-6,
              f"fark {np.abs(O_f - O_s_n).max():.2e}; blok hesaplanan {ist['hesaplanan']}, atlanan {ist['atlanan']}")
    # ölçek: büyük skorlar da doğru mu (satır başına e^m_eski-m_yeni gerçekten gerekli)
    Qb, Kb = Q * 12, K * 12
    O_b, _ = standart_dikkat(Qb, Kb, V)
    O_fb, _, _ = flash_np(Qb, Kb, V, 16, 16, sira="fa1")
    dogru("büyük skorlar (q,k x12)", np.abs(O_fb - O_b).max() < 1e-6, f"fark {np.abs(O_fb - O_b).max():.2e}")

    baslik("5. Nedensel maskede blok atlama (T=256)")
    Tn, dn = 256, 16
    Qn, Kn, Vn = (rng.normal(size=(Tn, dn)) for _ in range(3))
    for blok in (16, 32, 64):
        izin_n = np.tril(np.ones((Tn, Tn), dtype=bool))
        _, _, i_d = flash_np(Qn, Kn, Vn, blok, blok, sira="fa2")
        _, _, i_n = flash_np(Qn, Kn, Vn, blok, blok, nedensel=True, sira="fa2")
        tr = Tn // blok
        print(f"blok {blok:3d}: {tr}x{tr}={tr * tr} blok; nedensel hesaplanan {i_n['hesaplanan']} (beklenen {tr * (tr + 1) // 2}), "
              f"atlanan {i_n['atlanan']}; oran {i_n['hesaplanan'] / i_d['hesaplanan']:.4f}; K,V okuma {i_n['okunan'] / i_d['okunan']:.4f}")
    print("sınır: Tr büyüdükçe oran (Tr+1)/(2Tr) -> 1/2 (FlashAttention-2 §3.1.1: ~yarı blok atlanır)")

    # ---------------------------------------------------------------- 6. geri geçiş
    baslik("6. Geri geçiş: P saklanmaz, lse ile yeniden hesaplanır (float64)")
    Tg, dg = 70, 8
    Qg, Kg, Vg = (rng.normal(size=(Tg, dg)) for _ in range(3))
    dOg = rng.normal(size=(Tg, dg))
    for ned in (False, True):
        izin_g = np.tril(np.ones((Tg, Tg), dtype=bool)) if ned else None
        O_g, lse_g, _ = flash_np(Qg, Kg, Vg, 16, 16, nedensel=ned, sira="fa2")
        dQ, dK, dV = flash_geri_np(Qg, Kg, Vg, O_g, dOg, lse_g, 16, 16, nedensel=ned)
        tq, tk, tv = (torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in (Qg, Kg, Vg))
        S = tq @ tk.T / math.sqrt(dg)
        if ned:
            S = S.masked_fill(torch.triu(torch.ones(Tg, Tg, dtype=torch.bool), 1), float("-inf"))
        torch.softmax(S, -1).matmul(tv).backward(torch.tensor(dOg))
        fq, fk, fv = (np.abs(a - b.grad.numpy()).max() for a, b in ((dQ, tq), (dK, tk), (dV, tv)))
        dogru(f"geri geçiş nedensel={ned} (dQ, dK, dV) = otomatik türev", max(fq, fk, fv) < 1e-9,
              f"farklar {fq:.1e}, {fk:.1e}, {fv:.1e}")
    sakla_std = Tg * Tg
    sakla_fa = Tg
    print(f"geri geçiş için saklanan: standart P {sakla_std} eleman (T^2); FlashAttention lse {sakla_fa} eleman (T). T=8192: {8192**2:,} ve {8192:,}")

    # ---------------------------------------------------------------- 7. HBM erişim sayımı
    baslik("7. HBM erişim modeli: standart Theta(Nd+N^2) ve FlashAttention Theta(N^2 d^2 / M)")
    d_m, M_el = 64, 51200                                              # M: ~100 KB SRAM, fp16 -> 51 200 eleman
    print(f"d={d_m}, SRAM M={M_el} eleman (~100 KB, fp16)")
    print(f"{'N':>6} {'standart':>14} {'flash':>14} {'oran':>7} {'Br':>4} {'Bc':>5} {'Tc':>4}")
    Ns = [256, 512, 1024, 2048, 4096, 8192, 16384]
    st_l, fl_l = [], []
    for N in Ns:
        a = hbm_standart(N, d_m)
        b, Br_, Bc_, Tc_ = hbm_flash(N, d_m, M_el)
        st_l.append(a); fl_l.append(b)
        print(f"{N:6d} {a:14,d} {b:14,d} {a / b:7.2f} {Br_:4d} {Bc_:5d} {Tc_:4d}")
    # sayılan (döngüden) = formül
    Nt = 512
    _, Br_, Bc_, Tc_ = hbm_flash(Nt, d_m, M_el)
    Qt, Kt, Vt = (rng.normal(size=(Nt, d_m)) for _ in range(3))
    _, _, ist = flash_np(Qt, Kt, Vt, Br_, Bc_, sira="fa1")
    formul, *_ = hbm_flash(Nt, d_m, M_el)
    dogru(f"N={Nt}: döngüde sayılan okuma+yazma = formül", ist["okunan"] + ist["yazilan"] == formul,
          f"{ist['okunan'] + ist['yazilan']:,} ve {formul:,}")
    b_, Br_, Bc_, Tc_ = hbm_flash(1024, 64, M_el)
    sram = 2 * Bc_ * 64 + 2 * Br_ * 64 + Br_ * Bc_ + 4 * Br_
    print(f"SRAM'e sığma (N=1024, d=64): K_j+V_j {2 * Bc_ * 64} + Q_i+O_i {2 * Br_ * 64} + S_ij {Br_ * Bc_} + (l,m) {4 * Br_} = {sram} <= M={M_el}: {sram <= M_el}")
    print(f"tahmin M/(3 d^2) = {M_el / (3 * 64 * 64):.2f}; N=16384 ölçülen oran {hbm_standart(16384, 64) / hbm_flash(16384, 64, M_el)[0]:.2f}")
    Qt2, Kt2, Vt2 = (rng.normal(size=(1024, 64)) for _ in range(3))
    for (bq, bk_) in ((64, 200), (128, 128)):
        _, _, i1 = flash_np(Qt2, Kt2, Vt2, bq, bk_, sira="fa1")
        _, _, i2 = flash_np(Qt2, Kt2, Vt2, bq, bk_, sira="fa2")
        print(f"N=1024, Br={bq}, Bc={bk_}: HBM eleman (okunan+yazılan) FA1 sırası {i1['okunan'] + i1['yazilan']:,}; FA2 sırası {i2['okunan'] + i2['yazilan']:,}")
    print("SRAM büyüklüğüne bağımlılık (N=4096, d=64): M büyüdükçe Tc küçülür, erişim ~1/M iner")
    for Mx in (12800, 51200, 204800, 819200):
        b, Br_, Bc_, Tc_ = hbm_flash(4096, 64, Mx)
        print(f"  M={Mx:7d}: Bc={Bc_:4d}, Tc={Tc_:3d}, erişim {b:12,d}, standart/flash {hbm_standart(4096, 64) / b:6.2f}")

    # ---------------------------------------------------------------- 8. aritmetik yoğunluk
    baslik("8. Aritmetik yoğunluk: standart dikkat bellek sınırlı")
    for T_, d_ in ((1024, 64), (4096, 64), (4096, 128)):
        flop = 4 * T_ * T_ * d_                                        # QK^T ve PV: iki matris çarpımı, 2 T^2 d her biri
        bayt_std = 2 * hbm_standart(T_, d_)                            # fp16: 2 bayt/eleman
        bayt_fl = 2 * hbm_flash(T_, d_, M_el)[0]
        print(f"T={T_}, d={d_}: FLOP {flop:.3e}; standart {bayt_std:.3e} bayt -> {flop / bayt_std:5.1f} FLOP/bayt; "
              f"flash {bayt_fl:.3e} bayt -> {flop / bayt_fl:5.1f} FLOP/bayt")

    # ---------------------------------------------------------------- 9. hatalar
    baslik("9. Hata gösterimleri (float64, T=100, d=16, blok 16)")
    O_ok, _, _ = flash_np(Q, K, V, 16, 16, sira="fa1")
    O_yanlis, _, _ = flash_np(Q, K, V, 16, 16, sira="fa1", yeniden_olcek=False)
    print(f"Hata 1: e^(m_eski-m_yeni) çarpanı unutuldu: en büyük fark {np.abs(O_yanlis - O_s).max():.3f} (doğru {np.abs(O_ok - O_s).max():.1e})")
    # hata 2: her bloğu ayrı softmax'la normalleştirip ortalama
    bloklar = []
    for j0 in range(0, T, 25):
        Sj = Q @ K[j0:j0 + 25].T / 4.0
        Pj = np.exp(Sj - Sj.max(1, keepdims=True))
        bloklar.append((Pj / Pj.sum(1, keepdims=True)) @ V[j0:j0 + 25])
    O_ort = np.mean(bloklar, axis=0)
    print(f"Hata 2: her bloğun softmax'ı ayrı alınıp ortalandı: en büyük fark {np.abs(O_ort - O_s).max():.3f}")
    # hata 3: tümüyle maskeli satır/blok -> nan
    izin_pad = np.ones((T, T), dtype=bool)
    izin_pad[:8, :16] = False                                          # ilk 8 sorgu, ilk anahtar bloğunu göremiyor (sol dolgu gibi)
    izin_pad[:8, 16:20] = True
    with np.errstate(invalid="ignore", divide="ignore"):
        O_nan, _, _ = flash_np(Q, K, V, 16, 16, izin=izin_pad, sira="fa1", guvenli=False)
    O_ok2, _, _ = flash_np(Q, K, V, 16, 16, izin=izin_pad, sira="fa1", guvenli=True)
    O_ref, _ = standart_dikkat(Q, K, V, izin_pad)
    print(f"Hata 3: satır ilk blokta tümüyle maskeli: guvenli=False nan sayısı {int(np.isnan(O_nan).sum())}; "
          f"guvenli=True nan {int(np.isnan(O_ok2).sum())}, fark {np.abs(O_ok2 - O_ref).max():.1e}")
    # hata 4: FLOP artar
    Tf, df = 4096, 64
    fl_std = 4 * Tf * Tf * df + 5 * Tf * Tf                            # iki matmul + softmax ~5 işlem/eleman (yaklaşık)
    print(f"Hata 4: 'FlashAttention FLOP azaltır' yanlış. İleri FLOP matmul: {4 * Tf * Tf * df:.3e} her ikisinde; geri geçişte yeniden hesap "
          f"QK^T'yi bir kez daha ekler: standart ileri+geri 4+8=12 T^2 d, flash 4+10=14 T^2 d (2205.14135 Şekil 2: 66,6 -> 75,2 GFLOP)")
    print(f"        oran 14/12 = {14 / 12:.2f}; kâğıttaki 75,2/66,6 = {75.2 / 66.6:.2f}")

    # ---------------------------------------------------------------- 10. GPU ölçümü
    baslik("10. GPU: RTX 5070 Ti, fp16, B=1, H=8, d=64")
    gpu_satir = []
    if AYGIT == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        B_, H_, d_g = 1, 8, 64
        girdi = {}

        def olustur(T_):
            g = torch.Generator(device="cuda").manual_seed(T_)
            return tuple(torch.randn(B_, H_, T_, d_g, device="cuda", dtype=torch.float16, generator=g) for _ in range(3))

        # doğruluk: SDPA arka uçları ve döşeme, float32 standarda göre
        q, k, v = olustur(1024)
        ref = standart_gpu(q.float(), k.float(), v.float(), True)
        for ad_, bk in (("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION), ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
                        ("MATH", SDPBackend.MATH), ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION)):
            try:
                with sdpa_kernel(bk):
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                print(f"SDPA {ad_:20s}: çalıştı; fp32 standarda fark {(o.float() - ref).abs().max().item():.2e}")
            except Exception as e:
                print(f"SDPA {ad_:20s}: çalışmadı ({type(e).__name__})")
        am = torch.ones(1024, 1024, dtype=torch.bool, device="cuda").tril()
        for ad_, bk, kw_, girdi_ in (("FLASH + bool attn_mask", SDPBackend.FLASH_ATTENTION, {"attn_mask": am}, (q, k, v)),
                                     ("EFFICIENT + bool attn_mask", SDPBackend.EFFICIENT_ATTENTION, {"attn_mask": am}, (q, k, v)),
                                     ("FLASH + fp32 girdi", SDPBackend.FLASH_ATTENTION, {"is_causal": True}, tuple(t.float() for t in (q, k, v)))):
            try:
                with sdpa_kernel(bk):
                    F.scaled_dot_product_attention(*girdi_, **kw_)
                print(f"SDPA {ad_}: çalıştı")
            except Exception as e:
                print(f"SDPA {ad_}: çalışmadı ({type(e).__name__})")
        o_t = tiled_gpu(q, k, v, True)
        print(f"PyTorch döşeme (Br=Bc=128): fp32 standarda fark {(o_t.float() - ref).abs().max().item():.2e} (fp16 çıktı yuvarlaması dahil)")
        o_s16 = standart_gpu(q, k, v, True)
        print(f"fp16 standart (S, P fp16): fp32 standarda fark {(o_s16.float() - ref).abs().max().item():.2e}")

        qw, kw, vw = olustur(2048)                                     # ısınma: cuBLAS ve çekirdek yüklemesi tabloya girmesin
        for _ in range(3):
            standart_gpu(qw, kw, vw, True)
            tiled_gpu(qw, kw, vw, True)
            for bk in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
                with sdpa_kernel(bk):
                    F.scaled_dot_product_attention(qw, kw, vw, is_causal=True)
        torch.cuda.synchronize()
        del qw, kw, vw
        print(f"\n{'T':>6} | {'standart ms':>11} {'MB':>8} | {'SDPA-flash ms':>13} {'MB':>7} | {'SDPA-verimli ms':>15} {'MB':>7} | {'döşeme ms':>9} {'MB':>7}")
        Ts = [512, 1024, 2048, 4096, 8192, 16384, 32768]
        sonuc = {"T": Ts, "std": [], "std_mb": [], "fl": [], "fl_mb": [], "ef": [], "ef_mb": [], "ti": [], "ti_mb": []}
        for T_ in Ts:
            q, k, v = olustur(T_)
            satir = [T_]
            for anahtar, fn, T_sinir in (
                ("std", lambda: standart_gpu(q, k, v, True), 8192),
                ("fl", None, 10**9), ("ef", None, 10**9),
                ("ti", lambda: tiled_gpu(q, k, v, True), 8192)):
                if anahtar in ("fl", "ef"):
                    bk = SDPBackend.FLASH_ATTENTION if anahtar == "fl" else SDPBackend.EFFICIENT_ATTENTION

                    def fn(bk=bk):
                        with sdpa_kernel(bk):
                            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
                if T_ > T_sinir:
                    sonuc[anahtar].append(float("nan")); sonuc[anahtar + "_mb"].append(float("nan"))
                    continue
                try:
                    ms = sure_ms(fn, tekrar=5 if anahtar == "ti" else 8, isinma=1 if anahtar == "ti" else 2)
                    mb = tepe_mb(fn)
                except Exception as e:
                    ms, mb = float("nan"), float("nan")
                sonuc[anahtar].append(ms); sonuc[anahtar + "_mb"].append(mb)
            f = lambda x: "      -" if math.isnan(x) else f"{x:7.2f}"
            print(f"{T_:6d} | {f(sonuc['std'][-1]):>11} {sonuc['std_mb'][-1]:8.1f} | {f(sonuc['fl'][-1]):>13} {sonuc['fl_mb'][-1]:7.1f} | "
                  f"{f(sonuc['ef'][-1]):>15} {sonuc['ef_mb'][-1]:7.1f} | {f(sonuc['ti'][-1]):>9} {sonuc['ti_mb'][-1]:7.1f}")
            del q, k, v
            torch.cuda.empty_cache()
        print("(\"-\": bu T için çalıştırılmadı; standart ve döşeme T<=8192. Bellek: ileri geçişte girdilerin ötesinde ayrılan tepe bellek, MB.)")

        # nedensel / nedensiz süre: blok atlama
        T_ = 4096
        q, k, v = olustur(T_)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            t_n = sure_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
            t_d = sure_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=False))
        print(f"\nnedensel / nedensiz süre (SDPA-flash, T=4096): {t_n:.3f} ms / {t_d:.3f} ms; oran {t_n / t_d:.2f} (blok atlama FLOP'u yarıya indirir; süre oranı bu T'de 0,5'ten büyük)")

        # ileri + geri
        T_ = 2048
        q, k, v = (t.clone().requires_grad_(True) for t in olustur(T_))

        def ileri_geri_std():
            o = standart_gpu(q, k, v, True); o.sum().backward()

        def ileri_geri_fl():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            o.sum().backward()
        a, b = sure_ms(ileri_geri_std), sure_ms(ileri_geri_fl)
        ma, mb = tepe_mb(ileri_geri_std), tepe_mb(ileri_geri_fl)
        print(f"ileri+geri T=2048: standart {a:.3f} ms, tepe {ma:.1f} MB; SDPA-flash {b:.3f} ms, tepe {mb:.1f} MB; hızlanma {a / b:.2f}")
        gpu_satir = sonuc
        print(f"toplam GPU tepe belleği (ölçüm boyunca): {TEPE[0] / 2**30:.2f} GiB")

    # ---------------------------------------------------------------- 11. şekiller
    baslik("11. Şekiller")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(Ns, st_l, "o-", label="standart  $\\Theta(Nd+N^2)$")
    ax[0].loglog(Ns, fl_l, "s-", label="FlashAttention  $\\Theta(N^2d^2/M)$")
    ax[0].set_xlabel("N (dizi uzunluğu)"); ax[0].set_ylabel("HBM erişimi (eleman)"); ax[0].legend(); ax[0].set_title("d=64, M=51 200")
    Ms = [6400, 12800, 25600, 51200, 102400, 204800, 409600]
    ax[1].semilogx(Ms, [hbm_standart(4096, 64) / hbm_flash(4096, 64, m_)[0] for m_ in Ms], "o-")
    ax[1].set_xlabel("SRAM boyutu M (eleman)"); ax[1].set_ylabel("standart / FlashAttention erişim oranı"); ax[1].set_title("N=4096, d=64")
    fig.tight_layout(); fig.savefig(CIKTI / "0014_hbm_erisim.png", dpi=110); plt.close(fig)
    if gpu_satir:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for an, ad_ in (("std", "standart"), ("fl", "SDPA flash"), ("ef", "SDPA verimli"), ("ti", "PyTorch döşeme")):
            ax[0].loglog(gpu_satir["T"], gpu_satir[an], "o-", label=ad_)
            ax[1].loglog(gpu_satir["T"], np.maximum(gpu_satir[an + "_mb"], 1e-3), "o-", label=ad_)
        ax[0].set_xlabel("T"); ax[0].set_ylabel("süre (ms)"); ax[0].legend(); ax[0].set_title("ileri, nedensel, fp16, H=8, d=64")
        ax[1].set_xlabel("T"); ax[1].set_ylabel("ek tepe bellek (MB)"); ax[1].set_title("girdilerin ötesi bellek")
        fig.tight_layout(); fig.savefig(CIKTI / "0014_gpu_olcum.png", dpi=110); plt.close(fig)
    print("şekiller: 0014_hbm_erisim.png, 0014_gpu_olcum.png")
    print(f"\ntoplam süre {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ana()
