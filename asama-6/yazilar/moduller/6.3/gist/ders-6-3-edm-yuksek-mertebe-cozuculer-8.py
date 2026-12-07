# ======================================================================
baslik("7. rho taraması ve stokastik churn")
print("Heun, sigma_min = 0,002, sigma_max = 80: RMS hata, N = 8 ve N = 18")
rho_liste = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
rho_sonuc = {}
for N in (8, 18):
    satir = []
    for rho in rho_liste:
        sg = karras(N, rho=rho)
        x = heun(sg[0] * z_ana + y0_ana, sg)
        satir.append(float(np.sqrt(((x - x_ref) ** 2).sum(1).mean())))
    rho_sonuc[N] = satir
    print(f"  N = {N:<3}(NFE {2 * N - 1}): " + "  ".join(f"rho={rho:g}: {v:.4g}" for rho, v in zip(rho_liste, satir)))


def heun_churn(x, sg, S_churn, S_tmin, S_tmax, S_noise, r_):
    """Makale Algoritma 2 (sigma(t) = t, s(t) = 1). Son adım sigma = 0'a Euler."""
    N = len(sg)
    sg = np.append(sg, 0.0)
    for i in range(N):
        gam = min(S_churn / N, math.sqrt(2) - 1) if S_tmin <= sg[i] <= S_tmax else 0.0
        e = S_noise * r_.standard_normal(x.shape)
        sh = sg[i] + gam * sg[i]
        xh = x + math.sqrt(sh ** 2 - sg[i] ** 2) * e
        d = (xh - D(xh, sh)) / sh
        xn = xh + (sg[i + 1] - sh) * d
        if sg[i + 1] != 0:
            d2 = (xn - D(xn, sg[i + 1])) / sg[i + 1]
            xn = xh + (sg[i + 1] - sh) * 0.5 * (d + d2)
        x = xn
    return x


churn_sonuc = {}
print("Churn: Heun rho=7, S_tmin = 0,05, S_tmax = 50, S_noise = 1, S_churn = gamma N (gamma <= sqrt(2) - 1);")
print(f"  kesilmiş W1 (3 tohum ortalaması), taban {taban:.4f}")
GAM = (0.0, 0.1, 0.2, 0.3, math.sqrt(2) - 1)
for N in (6, 10, 18):
    satir = []
    for gam in GAM:
        S = gam * N
        sg = karras(N)
        v = []
        for tohum in range(3):
            r_ = np.random.default_rng(100 + tohum)
            x = heun_churn(sg[0] * r_.standard_normal((n_ana, 2)) + y0_ana, sg, S, 0.05, 50.0, 1.0, r_)
            v.append(kesit_w1(x, x_dogru, yonler))
        satir.append(float(np.mean(v)))
    churn_sonuc[N] = satir
    print(f"  N = {N:<3}(NFE {2 * N - 1}): " + "  ".join(f"gamma={g:.3f}: {v:.4f}" for g, v in zip(GAM, satir)))
