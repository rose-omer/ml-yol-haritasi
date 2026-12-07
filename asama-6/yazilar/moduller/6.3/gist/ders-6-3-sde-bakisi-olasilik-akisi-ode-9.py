# ====================================================================== 8. tahmin-düzelt
baslik("8. Tahmin-düzelt (predictor-corrector): tahmin = ters SDE (EM), düzelt = Langevin (makale Algoritma 3 ve 5)")


def pc(x, N, r, snr, M=1):
    ts = zaman_agi(N)
    for k in range(N):
        t, dt = ts[k], ts[k] - ts[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
        tn = ts[k + 1]
        for _ in range(M):
            g = skor(x, tn)
            z = r.standard_normal(x.shape)
            eps_ = 2 * m_(tn) ** 2 * (snr * np.linalg.norm(z, axis=1).mean() / np.linalg.norm(g, axis=1).mean()) ** 2
            x = x + eps_ * g + math.sqrt(2 * eps_) * z
    return x


print("Her satır 3 bağımsız çalıştırmanın ortalaması ± std (W1: q_EPS tam örneğine; mod payı kuramı 0,7).")
print("Ağ çağrısı sayısı (NFE): tahmin 1, düzelt 1. SNR = r (makale Algoritma 5).")
print(f"{'örnekleyici':<26}{'NFE':>6}{'mod payı':>16}{'W1':>18}")


def uc_tohum(fn):
    pays, w1s = [], []
    for sd in (0, 1, 2):
        xt = np.random.default_rng(900 + sd).standard_normal((NS, 2))
        x = fn(xt, np.random.default_rng(1000 + sd))
        pay, _, w1 = olcut(x, REF, np.random.default_rng(1))
        pays.append(pay)
        w1s.append(w1)
    return np.mean(pays), np.std(pays), np.mean(w1s), np.std(w1s)


def satir(ad, nfe, fn):
    a, b_, c, d = uc_tohum(fn)
    print(f"{ad:<26}{nfe:6d}{a:9.4f} ± {b_:.4f}{c:10.4f} ± {d:.4f}")


satir("P25 (yalnız tahmin)", 25, lambda xt, r: ters_sde(xt, 25, r))
for N in (25, 50, 100):
    satir(f"P{2 * N} (yalnız tahmin)", 2 * N, lambda xt, r, N=N: ters_sde(xt, 2 * N, r))
    for snr in (0.05, 0.10, 0.16):
        satir(f"PC{N} (r = {snr:.2f})", 2 * N, lambda xt, r, N=N, snr=snr: pc(xt, N, r, snr))
