# ======================================================================
baslik("3. Ön koşullandırma ve eğitim kaybı (bölüm 5)")
print(f"karışımın sigma_data'sı (bileşen başına std): {SIGMA_VERI:.4f}")
sig_liste = np.array([0.002, 0.02, 0.2, 1.0, 1.9, 5.0, 20.0, 80.0])
cs = SIGMA_VERI ** 2 / (sig_liste ** 2 + SIGMA_VERI ** 2)
co = sig_liste * SIGMA_VERI / np.sqrt(sig_liste ** 2 + SIGMA_VERI ** 2)
ci = 1 / np.sqrt(sig_liste ** 2 + SIGMA_VERI ** 2)
lam_s = (sig_liste ** 2 + SIGMA_VERI ** 2) / (sig_liste * SIGMA_VERI) ** 2
print("sigma        c_skip     c_out      c_in       c_noise    lambda     lambda*c_out^2")
for k, s in enumerate(sig_liste):
    print(f"{s:<12g} {cs[k]:<10.6f} {co[k]:<10.6f} {ci[k]:<10.6f} {0.25 * math.log(s):<10.6f} {lam_s[k]:<10.4g} {lam_s[k] * co[k] ** 2:.6f}")
# c_skip'in cout^2'yi en küçüklediği (makale (124)-(131)): ızgara taraması
cgrid = np.linspace(0, 1, 100001)
for s in (0.2, 1.9, 20.0):
    c2 = (1 - cgrid) ** 2 * SIGMA_VERI ** 2 + cgrid ** 2 * s ** 2
    print(f"sigma = {s}: argmin c_out^2 üzerinde c_skip = {cgrid[c2.argmin()]:.5f}; formül {SIGMA_VERI ** 2 / (s ** 2 + SIGMA_VERI ** 2):.5f}")
r = np.random.default_rng(3)
y = veri_ornek(400_000, r)
y = y - y.mean(0)                    # Var tanımı: ortalama çıkarılır
for s in (0.2, 1.9, 20.0):
    n_ = s * r.standard_normal(y.shape)
    c_s = SIGMA_VERI ** 2 / (s ** 2 + SIGMA_VERI ** 2)
    c_o = s * SIGMA_VERI / math.sqrt(s ** 2 + SIGMA_VERI ** 2)
    c_i = 1 / math.sqrt(s ** 2 + SIGMA_VERI ** 2)
    ft = (y[:, 0] - c_s * (y[:, 0] + n_[:, 0])) / c_o
    print(f"sigma = {s}: Var[c_in x] = {(c_i * (y[:, 0] + n_[:, 0])).var():.4f}; Var[F_hedef] = {ft.var():.4f}")
# log-normal p_train (Pmean = -1,2; Pstd = 1,2)
r = np.random.default_rng(4)
ln_s = -1.2 + 1.2 * r.standard_normal(1_000_000)
sg_tr = np.exp(ln_s)
print(f"p_train: medyan sigma = {np.median(sg_tr):.4f} (exp(-1,2) = {math.exp(-1.2):.4f}); P(0,05 < sigma < 5) = {((sg_tr > 0.05) & (sg_tr < 5)).mean():.4f}")
print(f"         P(sigma < 0,002) = {(sg_tr < 0.002).mean():.5f}; P(sigma > 80) = {(sg_tr > 80).mean():.6f}")
# ideal gürültü gidericinin normalleştirilmiş kaybı lambda(sigma) E||D(y+n) - y||^2 / d
print("ideal D için lambda(sigma) E||D(y+n;sigma) - y||^2 / 2 (sigma_data ile):")
r = np.random.default_rng(5)
y = veri_ornek(40_000, r)
kayip_ideal = []
for s in sig_liste:
    n_ = s * r.standard_normal(y.shape)
    e2 = ((D(y + n_, s) - y) ** 2).sum(1).mean() / 2
    l_ = (s ** 2 + SIGMA_VERI ** 2) / (s * SIGMA_VERI) ** 2
    kayip_ideal.append((float(s), float(e2), float(l_ * e2)))
    print(f"  sigma = {s:<8g} E||D - y||^2/2 = {e2:.6f}   lambda * (...) = {l_ * e2:.6f}")
