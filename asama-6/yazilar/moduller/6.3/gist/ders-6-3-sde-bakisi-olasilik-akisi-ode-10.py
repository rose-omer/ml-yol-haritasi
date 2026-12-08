# ====================================================================== 9. tam olabilirlik
baslik("9. ODE ile tam olabilirlik: ln p_eps(x) = ln p_T(x(T)) + integral div f~ dt  (makale (38)-(40))")


def f_tilde(x, t):
    return -0.5 * beta(t) * x - 0.5 * beta(t) * skor(x, t)


def div_ft(x, t, h=1e-5):
    d = np.zeros(len(x))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        d += (f_tilde(x + e, t)[:, j] - f_tilde(x - e, t)[:, j]) / (2 * h)
    return d


TEST = np.array([[-2.0, -2.0], [2.0, 2.0], [0.0, 0.0], [3.0, 0.0], [-1.0, 1.0], [2.5, 2.2]])
n_t = len(TEST)


def sag(t, y):
    x = y[:2 * n_t].reshape(n_t, 2)
    return np.concatenate([f_tilde(x, t).ravel(), div_ft(x, t)])


s = solve_ivp(sag, (EPS, 1.0), np.concatenate([TEST.ravel(), np.zeros(n_t)]), method="RK45", rtol=1e-9, atol=1e-11)
xT = s.y[:2 * n_t, -1].reshape(n_t, 2)
ell = s.y[2 * n_t:, -1]
tam = ln_q(TEST, EPS)
ode_n = ln_p_T_normal(xT) + ell
ode_q = ln_q(xT, 1.0) + ell
print(f"RK45 değerlendirme sayısı = {s.nfev}")
print(f"{'x':>16}{'tam ln q_eps':>14}{'ODE (önsel N(0,I))':>20}{'fark':>10}{'ODE (önsel q_T)':>18}{'fark':>11}")
for i in range(n_t):
    print(f"{str(TEST[i].tolist()):>16}{tam[i]:14.6f}{ode_n[i]:20.6f}{ode_n[i] - tam[i]:10.6f}{ode_q[i]:18.6f}"
          f"{ode_q[i] - tam[i]:11.2e}")
print(f"en büyük |fark|: önsel N(0,I) = {np.abs(ode_n - tam).max():.6f}; önsel q_T = {np.abs(ode_q - tam).max():.2e}")

# Hutchinson (makale (40)): epsilon^T J epsilon, J tek bir ileri-fark JVP ile
x = np.array([[0.5, -0.3]])
t = 0.4
tam_div = div_ft(x, t)[0]
print(f"\nHutchinson iz kestirimi, x = [0,5; -0,3], t = 0,4: tam diverjans = {tam_div:.6f}")
print(f"{'K (sonda sayısı)':>18}{'ortalama':>12}{'std (2000 tekrar)':>20}")
rh = np.random.default_rng(3)
hh = 1e-5
for K in (1, 10, 100, 1000):
    est = []
    for _ in range(2000):
        e = rh.choice([-1.0, 1.0], size=(K, 2))
        jvp = (f_tilde(x + hh * e, t) - f_tilde(x - hh * e, t)) / (2 * hh)           # (K, 2): J e
        est.append(np.mean((e * jvp).sum(1)))
    print(f"{K:18d}{np.mean(est):12.6f}{np.std(est):20.6f}")

# ====================================================================== şekiller
baslik("Şekiller")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
a_ = np.linspace(-4.5, 4.5, 400)
for i, (ad, xx) in enumerate((("tam veri q_EPS", REF), ("ters SDE (EM, N=1000)", x_sde), ("ODE (RK45)", x_rk))):
    ax[i].hist(xx[:, 0], bins=kutu, density=True, color="#8fb4d9", edgecolor="white")
    ax[i].plot(a_, marj_pdf(a_, EPS), "k-", lw=1.2, label="kuram q_EPS")
    ax[i].set_title(ad)
    ax[i].set_xlabel("x1")
    ax[i].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0011_marjinal.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
Ns = [10, 25, 50, 100, 250, 1000]
for ad in ("ters SDE (EM)", "ODE Euler", "ODE Heun"):
    ax[0].loglog(Ns, [SONUC[(ad, N)][2] for N in Ns], "o-", label=ad)
ax[0].axhline(w1_taban, color="gray", ls=":", label="gürültü tabanı")
ax[0].set_xlabel("adım sayısı N")
ax[0].set_ylabel("dilimli W1")
ax[0].legend()
for ad in ("ters SDE (EM)", "ODE Euler", "ODE Heun"):
    ax[1].plot(Ns, [SONUC[(ad, N)][0] for N in Ns], "o-", label=ad)
ax[1].axhline(0.7, color="k", ls=":")
ax[1].set_xscale("log")
ax[1].set_xlabel("adım sayısı N")
ax[1].set_ylabel("mod payı (kuram 0,7)")
fig.tight_layout()
fig.savefig(CIKTI / "0011_adim_hatasi.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
y = np.load(CIKTI / "0011_yollar.npz")
for i, (ad, key) in enumerate((("ters SDE: yollar kırık", "sde"), ("olasılık akışı ODE: yollar düzgün", "ode"))):
    ax[i].plot(y["t"], y[key], lw=0.8)
    ax[i].set_title(ad)
    ax[i].set_xlabel("t (soldan sağa: 1 -> EPS)")
    ax[i].invert_xaxis()
ax[0].set_ylabel("x1")
fig.tight_layout()
fig.savefig(CIKTI / "0011_yollar.png", dpi=130)
plt.close(fig)

print("şekiller: 0011_marjinal.png, 0011_adim_hatasi.png, 0011_yollar.png")
print(f"toplam süre: {time.time() - T0:.1f} sn")
