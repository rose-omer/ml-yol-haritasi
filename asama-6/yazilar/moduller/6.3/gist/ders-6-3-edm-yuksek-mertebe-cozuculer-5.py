# ======================================================================
baslik("4. DDIM = Euler (sigma uzayı) = DPM-Solver-1")
r = np.random.default_rng(6)
zz = r.standard_normal((5000, 2))
N4 = 12
sg4 = karras(N4)
x_e = sg4[0] * zz
x_ddim = sg4[0] * zz
x_dpm1 = sg4[0] * zz
for i in range(N4 - 1):
    s_, t_ = sg4[i], sg4[i + 1]
    x_e = x_e + (t_ - s_) * eps(x_e, s_)
    # DDIM (eta = 0), Ders 0012 (12): x_vp = alfa x_hat, alfa^2 = 1/(1+sigma^2) = abar
    a_s, a_t = 1 / math.sqrt(1 + s_ ** 2), 1 / math.sqrt(1 + t_ ** 2)
    xv = a_s * x_ddim
    x0t = D(xv / a_s, s_)                                  # tahmin edilen x_0
    ep = (xv - a_s * x0t) / math.sqrt(1 - a_s ** 2)
    x_ddim = (a_t * x0t + math.sqrt(1 - a_t ** 2) * ep) / a_t
    # DPM-Solver-1 (3.7), VP koordinatı: lambda = ln(alfa/sigma_vp) = -ln sigma
    xv = a_s * x_dpm1
    h = math.log(s_ / t_)
    sig_t_vp = t_ * a_t                                    # sigma_vp = alfa * sigma_edm
    e_hat = (xv / a_s - D(xv / a_s, s_)) / s_
    xv = (a_t / a_s) * xv - sig_t_vp * math.expm1(h) * e_hat
    x_dpm1 = xv / a_t
print(f"N = {N4}, rho = 7: max |Euler(sigma) - DDIM (12)| = {np.abs(x_e - x_ddim).max():.3e}; max |Euler - DPM-Solver-1 (3.7)| = {np.abs(x_e - x_dpm1).max():.3e}")
