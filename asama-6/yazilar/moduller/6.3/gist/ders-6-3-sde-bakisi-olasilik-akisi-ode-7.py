# ====================================================================== 6. örnekleme
baslik("6. Örnekleme: ters VP-SDE (Euler-Maruyama) ve olasılık akışı ODE'si")
NS = 20000
ref_r = np.random.default_rng(123)
REF = q_ornek(NS, EPS, ref_r)                      # t = EPS'te tam q örneği
print(f"v(EPS = {EPS}) = {v_(EPS):.6f} (standart sapma {math.sqrt(v_(EPS)):.4f}); karşılaştırma: q_EPS'ten tam {NS} örnek")
pay0, std0, _ = olcut(REF, REF, np.random.default_rng(1))
REF2 = q_ornek(NS, EPS, np.random.default_rng(124))
_, _, w1_taban = olcut(REF2, REF, np.random.default_rng(1))
print(f"tam örnek: mod payı = {pay0:.4f} (kuram 0,7; std. hata {math.sqrt(0.21 / NS):.4f}); baskın mod std = {std0:.4f};"
      f" iki bağımsız tam örnek arası W1 (gürültü tabanı) = {w1_taban:.4f}")


def zaman_agi(N):
    return np.linspace(1.0, EPS, N + 1)


def ters_sde(x, N, r):
    ts = zaman_agi(N)
    for k in range(N):
        t, dt = ts[k], ts[k] - ts[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
    return x


def pf_hiz(x, t):
    """Geri zamanda ilerleyen olasılık akışı: x(t - dt) = x + hiz dt; hiz = b (x + skor)/2."""
    return 0.5 * beta(t) * (x + skor(x, t))


def pf_euler(x, N):
    ts = zaman_agi(N)
    for k in range(N):
        x = x + pf_hiz(x, ts[k]) * (ts[k] - ts[k + 1])
    return x


def pf_heun(x, N):
    ts = zaman_agi(N)
    for k in range(N):
        dt = ts[k] - ts[k + 1]
        k1 = pf_hiz(x, ts[k])
        k2 = pf_hiz(x + k1 * dt, ts[k + 1])
        x = x + 0.5 * (k1 + k2) * dt
    return x


def pf_rk45(x, t_bas, t_son, rtol=1e-6, atol=1e-8):
    n = x.shape[0]
    sayac = [0]

    def f(tau, y):                       # tau = ters zaman: t = t_bas - tau
        sayac[0] += 1
        return pf_hiz(y.reshape(n, 2), t_bas - tau).ravel()

    s = solve_ivp(f, (0.0, t_bas - t_son), x.ravel(), method="RK45", rtol=rtol, atol=atol)
    return s.y[:, -1].reshape(n, 2), sayac[0]


XT = np.random.default_rng(7).standard_normal((NS, 2))            # hepsinde aynı x_T
olc_r = np.random.default_rng(1)
SONUC = {}
print(f"\n{'yöntem':<22}{'N':>6}{'ağ çağrısı':>11}{'mod payı':>10}{'mod std':>9}{'W1':>9}")
for N in (10, 25, 50, 100, 250, 1000):
    for ad, fn, cagri in (("ters SDE (EM)", lambda x, N: ters_sde(x, N, np.random.default_rng(11)), 1),
                          ("ODE Euler", pf_euler, 1), ("ODE Heun", pf_heun, 2)):
        x = fn(XT.copy(), N)
        pay, std, w1 = olcut(x, REF, np.random.default_rng(1))
        SONUC[(ad, N)] = (pay, std, w1)
        print(f"{ad:<22}{N:6d}{cagri * N:11d}{pay:10.4f}{std:9.4f}{w1:9.4f}")
x_rk, nfe = pf_rk45(XT.copy(), 1.0, EPS)
pay, std, w1 = olcut(x_rk, REF, np.random.default_rng(1))
print(f"{'ODE RK45 (rtol 1e-6)':<22}{'-':>6}{nfe:11d}{pay:10.4f}{std:9.4f}{w1:9.4f}")
x_sde = ters_sde(XT.copy(), 1000, np.random.default_rng(11))

print("\nTohum dayanıklılığı (5 tohum; her biri 20000 örnek): ortalama ± std")
tab = {"tam örnek (taban)": [], "ODE RK45": [], "ters SDE (EM, N=1000)": []}
pays = {k: [] for k in tab}
for sd in range(5):
    xt = np.random.default_rng(500 + sd).standard_normal((NS, 2))
    cand = {"tam örnek (taban)": q_ornek(NS, EPS, np.random.default_rng(600 + sd)),
            "ODE RK45": pf_rk45(xt.copy(), 1.0, EPS)[0],
            "ters SDE (EM, N=1000)": ters_sde(xt.copy(), 1000, np.random.default_rng(700 + sd))}
    for ad, xx in cand.items():
        pay_, _, w1_ = olcut(xx, REF, np.random.default_rng(1))
        tab[ad].append(w1_)
        pays[ad].append(pay_)
for ad in tab:
    print(f"  {ad:<24} W1 = {np.mean(tab[ad]):.4f} ± {np.std(tab[ad]):.4f}   mod payı = {np.mean(pays[ad]):.4f} ± {np.std(pays[ad]):.4f}")

# aynı x_T'den ODE: aynı sonuç mu? (belirleyicilik)
a1 = pf_euler(XT[:5].copy(), 100)
a2 = pf_euler(XT[:5].copy(), 100)
print(f"belirleyicilik: aynı x_T, iki ODE çalıştırması arası en büyük fark = {np.abs(a1 - a2).max():.1e}")
b1 = ters_sde(XT[:5].copy(), 100, np.random.default_rng(1))
b2 = ters_sde(XT[:5].copy(), 100, np.random.default_rng(2))
print(f"aynı x_T, iki SDE çalıştırması (farklı gürültü) arası ortalama uzaklık = {np.linalg.norm(b1 - b2, axis=1).mean():.4f}")

# yollar (şekil için)
YOL_N = 12
ts = zaman_agi(400)
x_s = XT[:YOL_N].copy()
x_o = XT[:YOL_N].copy()
rr = np.random.default_rng(5)
yol_s, yol_o = [x_s[:, 0].copy()], [x_o[:, 0].copy()]
for k in range(400):
    t, dt = ts[k], ts[k] - ts[k + 1]
    b = beta(t)
    x_s = x_s + (0.5 * b * x_s + b * skor(x_s, t)) * dt + math.sqrt(b * dt) * rr.standard_normal(x_s.shape)
    x_o = x_o + pf_hiz(x_o, t) * dt
    yol_s.append(x_s[:, 0].copy())
    yol_o.append(x_o[:, 0].copy())
np.savez(CIKTI / "0011_yollar.npz", t=ts, sde=np.array(yol_s), ode=np.array(yol_o))
