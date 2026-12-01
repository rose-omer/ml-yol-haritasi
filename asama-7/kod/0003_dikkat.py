"""Ders 0003 — Gömme ve ölçekli nokta çarpımı dikkat.

NumPy ile tek başlı dikkatin ileri ve geri geçişi, sayısal gradyan denetimi,
torch.nn.functional.scaled_dot_product_attention ile karşılaştırma.
Bölümler: (1) gömme = one-hot çarpımı ve gömme gradyanı, (2) Var(q.k) = d_k,
(3) softmax doygunluğu, (4) elle örnek, (5) sayısal gradyan, (6) SDPA,
(7) permütasyon eşdeğişirliği, (8) süre ve bellek, (9) ısı haritaları.
Yalnız CPU. Tohum sabit. Çalıştırma birkaç saniye sürer.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekransız çizim
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

CIKTI = Path(__file__).resolve().parent / "cikti"


def softmax(S):
    """Satır bazlı (son eksen) kararlı softmax: önce satırın en büyüğü çıkarılır."""
    S = S - S.max(axis=-1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=-1, keepdims=True)


def dikkat_ileri(X, Wq, Wk, Wv):
    """X: (T, d). Dönüş: O (T, d_v) ve geri geçiş için önbellek."""
    Q, K, V = X @ Wq, X @ Wk, X @ Wv          # (T, d_k), (T, d_k), (T, d_v)
    c = 1.0 / np.sqrt(Wq.shape[1])            # 1 / sqrt(d_k)
    S = c * (Q @ K.T)                         # (T, T) skor matrisi
    A = softmax(S)                            # (T, T), her satırın toplamı 1
    O = A @ V                                 # (T, d_v)
    return O, (X, Q, K, V, S, A, c)


def dikkat_geri(G, onbellek, Wq, Wk, Wv):
    """G = dL/dO (T, d_v). Dersteki türetmenin birebir kodu."""
    X, Q, K, V, S, A, c = onbellek
    dV = A.T @ G                                          # dL/dV = A^T G
    dA = G @ V.T                                          # dL/dA = G V^T
    dS = A * (dA - (A * dA).sum(axis=-1, keepdims=True))  # satır bazlı softmax VJP
    dQ = c * dS @ K                                       # dL/dQ = c dS K
    dK = c * dS.T @ Q                                     # dL/dK = c dS^T Q
    return {"V": dV, "A": dA, "S": dS, "Q": dQ, "K": dK,
            "Wq": X.T @ dQ, "Wk": X.T @ dK, "Wv": X.T @ dV,
            "X": dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T}       # X üç yoldan kullanılır: toplam


def bolum(baslik):
    print(f"\n=== {baslik} ===")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    torch.manual_seed(0)
    CIKTI.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    bolum("1. Gömme: one-hot çarpımı = satır okuma; gradyan yalnız görülen satırlarda")
    rng = np.random.default_rng(0)
    V_boy, d = 10, 4                                   # sözlük boyutu |V| ve gömme boyutu d
    E = rng.normal(size=(V_boy, d))                    # gömme tablosu (|V|, d)
    idx = np.array([3, 1, 3, 7])                       # T = 4 token; 3 iki kez geçiyor
    H = np.eye(V_boy)[idx]                             # one-hot matrisi (T, |V|)
    print("max |H E - E[idx]| =", np.abs(H @ E - E[idx]).max())
    G = rng.normal(size=(len(idx), d))                 # yukarıdan gelen dL/dX (T, d)
    dE = H.T @ G                                       # dL/dE = H^T dL/dX
    print("gradyanı sıfır olmayan satırlar:", np.nonzero(np.abs(dE).sum(axis=1))[0].tolist())
    print("dE[3] - (G[0] + G[2]) en büyük fark:", np.abs(dE[3] - (G[0] + G[2])).max())
    emb = torch.nn.Embedding(V_boy, d, dtype=torch.float64)
    with torch.no_grad():
        emb.weight.copy_(torch.from_numpy(E))
    (emb(torch.from_numpy(idx)) * torch.from_numpy(G)).sum().backward()
    print("nn.Embedding gradyanı ile fark:", np.abs(emb.weight.grad.numpy() - dE).max())

    # ------------------------------------------------------------------
    bolum("2. Var(q.k) = d_k (bağımsız, ortalama 0, varyans 1 bileşenler)")
    rng = np.random.default_rng(1)
    N = 200_000
    for dk in [4, 16, 64, 256]:
        q = rng.normal(size=(N, dk))
        k = rng.normal(size=(N, dk))
        ic = (q * k).sum(axis=1)                       # N tane q.k
        print(f"d_k={dk:4d}: ortalama={ic.mean():+.3f}  Var(q.k)={ic.var():8.2f}  "
              f"Var(q.k/sqrt(d_k))={(ic / np.sqrt(dk)).var():.3f}")

    # ------------------------------------------------------------------
    bolum("3. Softmax doygunluğu: Jacobian'ın mutlak toplamı 2(1 - sum a^2)")
    a = softmax(rng.normal(size=6))
    J = np.diag(a) - np.outer(a, a)                    # softmax Jacobian'ı (Aşama 3, Ders 0007)
    print("özdeşlik denetimi: sum|J| =", round(np.abs(J).sum(), 12),
          " 2(1 - sum a^2) =", round(2 * (1 - (a ** 2).sum()), 12))
    T_d = 32
    dk_list = [4, 16, 64, 256, 1024]
    tablo = {"olceksiz": [], "olcekli": []}
    for dk in dk_list:
        Q = rng.normal(size=(200, T_d, dk))            # 200 deneme, T = 32
        K = rng.normal(size=(200, T_d, dk))
        Sham = Q @ K.transpose(0, 2, 1)                # ölçeksiz skor
        for ad, S in [("olceksiz", Sham), ("olcekli", Sham / np.sqrt(dk))]:
            A = softmax(S)
            amax = A.max(axis=-1).mean()               # satırdaki en büyük ağırlık
            jac = (2 * (1 - (A ** 2).sum(axis=-1))).mean()   # ortalama sum|J|
            tablo[ad].append((amax, jac))
        print(f"d_k={dk:5d}: ölçeksiz max a={tablo['olceksiz'][-1][0]:.3f} sum|J|={tablo['olceksiz'][-1][1]:.4f}"
              f" | ölçekli max a={tablo['olcekli'][-1][0]:.3f} sum|J|={tablo['olcekli'][-1][1]:.4f}")
    fig, eks = plt.subplots(1, 2, figsize=(9, 3.4))
    for ad, etiket in [("olceksiz", "ölçeksiz QKᵀ"), ("olcekli", "ölçekli QKᵀ/√d_k")]:
        eks[0].plot(dk_list, [x[0] for x in tablo[ad]], "o-", label=etiket)
        eks[1].plot(dk_list, [x[1] for x in tablo[ad]], "o-", label=etiket)
    eks[0].set_ylabel("satırdaki en büyük ağırlık (ort.)")
    eks[1].set_ylabel("Σ|J| = 2(1 − Σa²) (ort.)")
    eks[1].set_yscale("log")
    for ax in eks:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("d_k")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("T = 32, bileşenler N(0, 1): ölçek olmadan softmax doyar")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_doygunluk.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    bolum("4. Elle örnek: T = 3, d = 2, d_k = d_v = 2")
    X = np.array([[1., 0.], [0., 1.], [1., 1.]])
    Wq = np.array([[1., 0.], [1., 1.]])
    Wk = np.array([[0., 1.], [1., 0.]])
    Wv = np.array([[1., 0.], [0., 2.]])
    O, onb = dikkat_ileri(X, Wq, Wk, Wv)
    _, Q, K, V, S, A, c = onb
    print("Q =\n", Q, "\nK =\n", K, "\nV =\n", V)
    print("Q K^T =\n", Q @ K.T)
    print("S = Q K^T / sqrt(2) =\n", S)
    print("A = softmax(S) =\n", A, "\nsatır toplamları:", A.sum(axis=1))
    print("O = A V =\n", O)
    G = np.array([[1., 0.], [0., 1.], [0., 0.]])       # L = sum(G * O): dL/dO = G
    gr = dikkat_geri(G, onb, Wq, Wk, Wv)
    for ad in ["V", "A", "S", "Q", "K"]:
        print(f"dL/d{ad} =\n", gr[ad])
    print("dL/dS satır toplamlarının en büyük mutlak değeri:", f"{np.abs(gr['S'].sum(axis=1)).max():.1e}")
    A_elle = A.copy()

    # ------------------------------------------------------------------
    bolum("5. Sayısal gradyan denetimi (merkezi fark, h = 1e-6, float64)")
    rng = np.random.default_rng(2)
    T, d, dk, dv = 5, 4, 3, 2                           # d_k != d_v: şekil hatası yakalansın
    par = {"X": rng.normal(size=(T, d)), "Wq": rng.normal(size=(d, dk)),
           "Wk": rng.normal(size=(d, dk)), "Wv": rng.normal(size=(d, dv))}
    G = rng.normal(size=(T, dv))

    def kayip():
        O, _ = dikkat_ileri(par["X"], par["Wq"], par["Wk"], par["Wv"])
        return (G * O).sum()

    _, onb = dikkat_ileri(par["X"], par["Wq"], par["Wk"], par["Wv"])
    analitik = dikkat_geri(G, onb, par["Wq"], par["Wk"], par["Wv"])
    h, en_kotu = 1e-6, 0.0
    for ad, P in par.items():
        sayisal = np.zeros_like(P)
        for i in np.ndindex(P.shape):
            eski = P[i]
            P[i] = eski + h; Lp = kayip()
            P[i] = eski - h; Lm = kayip()
            P[i] = eski
            sayisal[i] = (Lp - Lm) / (2 * h)
        bag = np.abs(analitik[ad] - sayisal).max() / np.abs(sayisal).max()
        en_kotu = max(en_kotu, bag)
        print(f"{ad:3s} şekil={P.shape}  bağıl hata={bag:.2e}")
    print(f"en büyük bağıl hata {en_kotu:.2e} < 1e-7:", "GEÇTİ" if en_kotu < 1e-7 else "KALDI")

    # ------------------------------------------------------------------
    bolum("6. torch scaled_dot_product_attention ile karşılaştırma")
    _, Qn, Kn, Vn, _, An, _ = onb
    for tur, esik in [(torch.float64, 1e-12), (torch.float32, 1e-5)]:
        Qt, Kt, Vt = (torch.tensor(M, dtype=tur).view(1, 1, *M.shape).requires_grad_() for M in (Qn, Kn, Vn))
        Ot = F.scaled_dot_product_attention(Qt, Kt, Vt)   # varsayılan ölçek 1/sqrt(d_k)
        (Ot * torch.tensor(G, dtype=tur).view(1, 1, T, dv)).sum().backward()
        On, _ = dikkat_ileri(par["X"], par["Wq"], par["Wk"], par["Wv"])
        farklar = [np.abs(Ot.detach().numpy()[0, 0] - On).max(),
                   np.abs(Qt.grad.numpy()[0, 0] - analitik["Q"]).max(),
                   np.abs(Kt.grad.numpy()[0, 0] - analitik["K"]).max(),
                   np.abs(Vt.grad.numpy()[0, 0] - analitik["V"]).max()]
        print(f"{str(tur):14s} O={farklar[0]:.1e} dQ={farklar[1]:.1e} dK={farklar[2]:.1e} "
              f"dV={farklar[3]:.1e}  eşik {esik:.0e}:", "GEÇTİ" if max(farklar) < esik else "KALDI")

    # ------------------------------------------------------------------
    bolum("7. Permütasyon eşdeğişirliği: f(PX) = P f(X)")
    rng = np.random.default_rng(3)
    T, d = 6, 8
    X = rng.normal(size=(T, d))
    Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))
    P = np.eye(T)[rng.permutation(T)]                   # permütasyon matrisi
    f = lambda Z: dikkat_ileri(Z, Wq, Wk, Wv)[0]
    print("konumsuz:  max|f(PX) - P f(X)| =", f"{np.abs(f(P @ X) - P @ f(X)).max():.1e}")
    konum = rng.normal(size=(T, d))                     # her konuma sabit bir vektör
    print("konumlu:   max|f(PX + C) - P f(X + C)| =",
          f"{np.abs(f(P @ X + konum) - P @ f(X + konum)).max():.2f}")

    # ------------------------------------------------------------------
    bolum("8. Süre ve bellek: T iki katına çıkınca")
    rng = np.random.default_rng(4)
    d = dk = 64
    Wq, Wk, Wv = (rng.normal(size=(d, dk)) / np.sqrt(d) for _ in range(3))
    onceki = None
    for T in [512, 1024, 2048, 4096]:
        X = rng.normal(size=(T, d))
        sureler = []
        for _ in range(5):
            t0 = time.perf_counter()
            dikkat_ileri(X, Wq, Wk, Wv)
            sureler.append(time.perf_counter() - t0)
        s = min(sureler)
        oran = "" if onceki is None else f"  oran={s / onceki:.1f}"
        print(f"T={T:5d}: süre={s * 1e3:8.2f} ms  S matrisi={T * T * 8 / 2**20:6.0f} MiB (float64){oran}")
        onceki = s

    # ------------------------------------------------------------------
    bolum("9. Isı haritaları")
    rng = np.random.default_rng(5)
    tokenlar = ["a", "b", "c", "a", "b", "c", "d", "a"]  # tekrar eden token'lar, konum yok
    sozluk = {t: rng.normal(size=16) for t in "abcd"}
    X = np.stack([sozluk[t] for t in tokenlar])
    Wq, Wk = rng.normal(size=(16, 16)) / 4, rng.normal(size=(16, 16)) / 4
    A_tekrar = dikkat_ileri(X, Wq, Wk, np.eye(16))[1][5]
    ayni = [i for i, t in enumerate(tokenlar) if t == "a"]
    print("aynı token 'a' (konum", ayni, ") satırları arasındaki en büyük fark:",
          f"{np.abs(A_tekrar[ayni] - A_tekrar[ayni[0]]).max():.1e}")
    T, dk = 10, 256
    Q, K = rng.normal(size=(T, dk)), rng.normal(size=(T, dk))
    A_ham, A_olc = softmax(Q @ K.T), softmax(Q @ K.T / np.sqrt(dk))
    print(f"d_k=256, T=10: ölçeksiz satır başı en büyük ağırlık ort.={A_ham.max(1).mean():.3f}, "
          f"ölçekli={A_olc.max(1).mean():.3f}")
    fig, eks = plt.subplots(2, 2, figsize=(9, 8.2))
    paneller = [(A_elle, ["x1", "x2", "x3"], "(a) elle örnek, d_k = 2"),
                (A_tekrar, tokenlar, "(b) konumsuz: aynı token, aynı satır"),
                (A_ham, list(range(T)), "(c) ölçeksiz, d_k = 256"),
                (A_olc, list(range(T)), "(d) ölçekli, d_k = 256")]
    for ax, (M, et, bas) in zip(eks.ravel(), paneller):
        im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(et)), et)
        ax.set_yticks(range(len(et)), et)
        ax.set_xlabel("anahtar j (bakılan token)")
        ax.set_ylabel("sorgu i (bakan token)")
        ax.set_title(bas, fontsize=10)
        if M.shape[0] <= 3:
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k")
    fig.colorbar(im, ax=eks, shrink=0.6, label="ağırlık a_ij (satır toplamı 1)")
    fig.savefig(CIKTI / "0003_isi_haritalari.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("PNG yazıldı: 0003_doygunluk.png, 0003_isi_haritalari.png")
