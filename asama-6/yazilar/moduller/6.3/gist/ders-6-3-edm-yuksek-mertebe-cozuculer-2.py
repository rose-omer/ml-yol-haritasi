# ======================================================================
baslik("1. Elle örnek: tek boyutlu Gauss verisi y ~ N(0, 0,5^2), sigma_data = 0,5")
sd = 0.5
sg_ = 2.0
cskip = sd ** 2 / (sg_ ** 2 + sd ** 2)
cout = sg_ * sd / math.sqrt(sg_ ** 2 + sd ** 2)
cin = 1 / math.sqrt(sg_ ** 2 + sd ** 2)
cnoise = 0.25 * math.log(sg_)
lam = (sg_ ** 2 + sd ** 2) / (sg_ * sd) ** 2
print(f"sigma = {sg_}: c_skip = {cskip:.6f}, c_out = {cout:.6f}, c_in = {cin:.6f}, c_noise = {cnoise:.6f}")
print(f"lambda(sigma) = {lam:.6f}; lambda * c_out^2 = {lam * cout ** 2:.6f}")
print(f"c_skip^2 sigma^2 + (1 - c_skip)^2 sigma_data^2 = {cskip ** 2 * sg_ ** 2 + (1 - cskip) ** 2 * sd ** 2:.6f}; c_out^2 = {cout ** 2:.6f}")
r = np.random.default_rng(0)
yv = sd * r.standard_normal(2_000_000)
nv = sg_ * r.standard_normal(2_000_000)
xin = cin * (yv + nv)
ftg = (yv - cskip * (yv + nv)) / cout
print(f"Monte Carlo (2e6): Var[c_in (y+n)] = {xin.var():.4f}; Var[F_hedef] = {ftg.var():.4f}")


def D1(x, s):                       # 1B ideal gürültü giderici: N(0, sd^2) verisi için
    return sd ** 2 / (sd ** 2 + s ** 2) * x


def x_tam(x_a, s_a, s_b):           # kapalı çözüm: x ~ sqrt(sd^2 + sigma^2)
    return x_a * math.sqrt(sd ** 2 + s_b ** 2) / math.sqrt(sd ** 2 + s_a ** 2)


xa, sa, sb = 1.5, 2.0, 1.0
Da = D1(xa, sa)
da = (xa - Da) / sa
x_eu = xa + (sb - sa) * da
x_e = x_tam(xa, sa, sb)
Db = D1(x_eu, sb)
db = (x_eu - Db) / sb
x_he = xa + (sb - sa) * 0.5 * (da + db)
print(f"x_a = {xa}, sigma: {sa} -> {sb}")
print(f"D(x_a; {sa}) = {Da:.6f}; d_a = (x_a - D)/sigma = {da:.6f}")
print(f"Euler: x = {x_eu:.6f}")
print(f"D(x_euler; {sb}) = {Db:.6f}; d' = {db:.6f}")
print(f"Heun:  x = {x_he:.6f}")
print(f"tam:   x = {x_e:.6f}; Euler hatası {x_eu - x_e:+.6f}; Heun hatası {x_he - x_e:+.6f}")
ms = math.sqrt(sa * sb)
u_ = xa + (ms - sa) * (xa - D1(xa, sa)) / sa
x_d2 = xa + (sb - sa) * (u_ - D1(u_, ms)) / ms
print(f"DPM-Solver-2: sigma_ara = {ms:.6f}, u = {u_:.6f}, D(u; sigma_ara) = {D1(u_, ms):.6f}, eps(u) = {(u_ - D1(u_, ms)) / ms:.6f}")
print(f"              x = {x_d2:.6f}, hata {x_d2 - x_e:+.6f}")
u2 = (ms / sa) * xa + (1 - ms / sa) * D1(xa, sa)
x_pp = (sb / sa) * xa + (1 - sb / sa) * D1(u2, ms)
print(f"DPM-Solver++(2S): u = {u2:.6f}, D(u; sigma_ara) = {D1(u2, ms):.6f}, oran sigma_son/sigma = {sb / sa:.4f}")
print(f"              x = {x_pp:.6f}, hata {x_pp - x_e:+.6f}")
sgr = karras(6)
print("rho = 7 ızgarası, N = 6 (sigma_max = 80, sigma_min = 0,002):", np.array2string(sgr, precision=6, suppress_small=True))
print("   (son nokta sigma_N = 0 eklenir) adım oranları sigma_{i+1}/sigma_i:", np.round(sgr[1:] / sgr[:-1], 4))
print("   adım uzunlukları sigma_i - sigma_{i+1}:", np.round(sgr[:-1] - sgr[1:], 4))
lg = lam_duzgun(6)
print("lambda-düzgün ızgara N = 6:", np.array2string(lg, precision=6, suppress_small=True))
tg = t_duzgun(6)
print("t-düzgün (VP) ızgara N = 6:", np.array2string(tg, precision=6, suppress_small=True))
