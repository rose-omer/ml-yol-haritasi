# ======================================================================
baslik("2. EDM ODE'si ile Song ve ark. (13): sayısal eşdeğerlik")
r = np.random.default_rng(1)
xs = 3.0 * r.standard_normal((2000, 2))
tt = 0.37
sc_ = math.exp(-0.5 * Bint(tt))
sg_t = float(sig_vp(tt))
be = BMIN + tt * (BMAX - BMIN)
xvp = sc_ * xs
song = -0.5 * be * xvp - 0.5 * be * (skor(xvp / sc_, sg_t) / sc_)          # f x - (1/2) g^2 grad ln p_t
# Algoritma 1 satır 4: d = (sigma'/sigma + s'/s) x - (sigma' s / sigma) D(x/s; sigma)
sdot_s = -0.5 * be                                    # s'/s
sigdot = 0.5 * math.exp(Bint(tt)) * be / sg_t           # sigma'(t) = d/dt sqrt(e^B - 1)
edm4 = (sigdot / sg_t + sdot_s) * xvp - (sigdot * sc_ / sg_t) * D(xvp / sc_, sg_t)
print(f"t = {tt}: s = {sc_:.6f}, sigma = {sg_t:.6f}, beta = {be:.4f}")
print(f"max |Song (13) - EDM Algoritma 1 satır 4| = {np.abs(song - edm4).max():.3e} (bileşen ölçeği {np.abs(song).max():.2f})")
print(f"g^2/2 = s^2 sigma' sigma kontrolü: {0.5 * be:.6f} vs {sc_ ** 2 * sigdot * sg_t:.6f}")

# akış eşdeğerliği: VP akışı (t'de) ile EDM akışı (sigma'da), ince çözüm
r = np.random.default_rng(2)
n_ak = 300
z = r.standard_normal((n_ak, 2))
t_a, t_b = float(t_vp(SMAX)), float(t_vp(SMIN))
x0h = SMAX * z


def f_edm(s, y):
    x = y.reshape(-1, 2)
    return eps(x, s).ravel()


sol_e = solve_ivp(f_edm, (SMAX, SMIN), x0h.ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_edm_son = sol_e.y[:, -1].reshape(-1, 2)


def f_vp(t, y):
    x = y.reshape(-1, 2)
    s_t = math.exp(-0.5 * Bint(t))
    sg_ = float(sig_vp(t))
    b = BMIN + t * (BMAX - BMIN)
    return (-0.5 * b * x - 0.5 * b * skor(x / s_t, sg_) / s_t).ravel()


sol_v = solve_ivp(f_vp, (t_a, t_b), (math.exp(-0.5 * Bint(t_a)) * x0h).ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_vp_son = sol_v.y[:, -1].reshape(-1, 2) / math.exp(-0.5 * Bint(t_b))
print(f"VP akışı t: {t_a:.4f} -> {t_b:.6f}; EDM akışı sigma: {SMAX} -> {SMIN}")
print(f"max |x_VP(t_min)/s - x_EDM(sigma_min)| = {np.abs(x_vp_son - x_edm_son).max():.3e}  (NFE: {sol_v.nfev} ve {sol_e.nfev})")


def f_ve(t, y):                     # VE: sigma(t) = sqrt(t), s = 1; dx/dt = -(1/2) grad ln p(x; sqrt t)
    x = y.reshape(-1, 2)
    return (-0.5 * skor(x, math.sqrt(t))).ravel()


sol_ve = solve_ivp(f_ve, (SMAX ** 2, SMIN ** 2), x0h.ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_ve_son = sol_ve.y[:, -1].reshape(-1, 2)
print(f"VE akışı t = sigma^2: {SMAX ** 2:.0f} -> {SMIN ** 2:.6f}; max |x_VE - x_EDM| = {np.abs(x_ve_son - x_edm_son).max():.3e}")
print(f"çözüm D(x_EDM; sigma_min) ile veri ortalaması: |D - x| max = {np.abs(D(x_edm_son, SMIN) - x_edm_son).max():.3e}")
# DDPM ile bağ: abar_t -> sigma
beta_d, alfa_d, abar_d = d9.takvim(1000)
sig_ddpm = np.sqrt((1 - abar_d.numpy()) / abar_d.numpy())
print(f"DDPM (Ders 0009) takvimi: sigma_j = sqrt((1 - abar_j)/abar_j): j = 1: {sig_ddpm[0]:.6f}, j = 500: {sig_ddpm[499]:.6f}, j = 1000: {sig_ddpm[999]:.4f}")
print(f"   s_j = sqrt(abar_j) = 1/sqrt(1 + sigma_j^2): j = 1000: {math.sqrt(abar_d[999].item()):.6f} vs {1 / math.sqrt(1 + sig_ddpm[999] ** 2):.6f}")
