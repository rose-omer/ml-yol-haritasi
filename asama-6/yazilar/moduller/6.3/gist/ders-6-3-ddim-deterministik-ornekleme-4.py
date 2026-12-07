# ============================================================ 1. elle örnek
baslik("1. Elle örnek: tek bir DDIM adımı (skaler)")
ab, ap = 0.5, 0.8                      # abar_t, abar_(t-1)
xt, eh = 0.9, 0.4                      # x_t, eps_hat
al = ab / ap
print(f"abar_t = {ab}, abar_(t-1) = {ap}, alpha_t = abar_t/abar_(t-1) = {al}, beta_t = {1 - al}")
print(f"sqrt(abar_t) = {math.sqrt(ab):.6f}, sqrt(1 - abar_t) = {math.sqrt(1 - ab):.6f}, "
      f"sqrt(abar_(t-1)) = {math.sqrt(ap):.6f}, sqrt(1 - abar_(t-1)) = {math.sqrt(1 - ap):.6f}")
x0h = (xt - math.sqrt(1 - ab) * eh) / math.sqrt(ab)
print(f"x_t = {xt}, eps_hat = {eh} -> x0_hat = (x_t - sqrt(1-abar_t) eps_hat)/sqrt(abar_t) = {x0h:.6f}")
print(f"tahmin edilen x0 terimi: sqrt(abar_(t-1)) x0_hat = {math.sqrt(ap) * x0h:.6f}")
for eta in (0.0, 0.5, 1.0):
    sg = sigma_eta(ab, ap, eta)
    c = math.sqrt(1 - ap - sg ** 2)
    print(f"eta = {eta}: sigma^2 = {sg ** 2:.6f}, sigma = {sg:.6f}, yön katsayısı sqrt(1 - abar_(t-1) - sigma^2) = {c:.6f}, "
          f"yön terimi = {c * eh:.6f}, belirleyici kısım = {math.sqrt(ap) * x0h + c * eh:.6f}")
mu_ddpm = math.sqrt(ap) * (1 - al) / (1 - ab) * x0h + math.sqrt(al) * (1 - ap) / (1 - ab) * xt
beta_s = (1 - ap) / (1 - ab) * (1 - al)
c1 = math.sqrt(1 - ap - sigma_eta(ab, ap, 1.0) ** 2)
print(f"DDPM sonsalı (DDPM (7)): mu_tilde = {mu_ddpm:.6f}, beta_tilde = {beta_s:.6f}; "
      f"eta = 1 DDIM ortalaması {math.sqrt(ap) * x0h + c1 * eh:.6f}, sigma^2 = {sigma_eta(ab, ap, 1.0) ** 2:.6f}")
# ODE (13): xbar = x / sqrt(abar), rho = sqrt((1 - abar)/abar)
rho, rho_p = math.sqrt((1 - ab) / ab), math.sqrt((1 - ap) / ap)
xb = xt / math.sqrt(ab)
xb_yeni = xb + (rho_p - rho) * eh
print(f"ODE biçimi (13): xbar_t = {xb:.6f}, rho_t = {rho:.6f}, rho_(t-1) = {rho_p:.6f}, "
      f"xbar_(t-1) = xbar_t + (rho_(t-1) - rho_t) eps_hat = {xb_yeni:.6f}, x_(t-1) = {xb_yeni * math.sqrt(ap):.6f} (eta = 0 ile aynı)")
xb15 = xb + 0.5 * (rho_p ** 2 - rho ** 2) / rho * eh
print(f"makale (15) (rho^2 üzerinden Euler): xbar_(t-1) = {xb15:.6f}, x_(t-1) = {xb15 * math.sqrt(ap):.6f}")
# tersine çevirme: aynı eps ile geri
x_prev = xb_yeni * math.sqrt(ap)
x0h2 = (x_prev - math.sqrt(1 - ap) * eh) / math.sqrt(ap)
print(f"tersine çevirme, eps sabit: x0_hat' = {x0h2:.6f}, x_t' = {math.sqrt(ab) * x0h2 + math.sqrt(1 - ab) * eh:.6f} (başlangıç {xt})")
x0h3 = (x_prev - math.sqrt(1 - ap) * 0.45) / math.sqrt(ap)
print(f"tersine çevirme, eps = 0,45 (ağ x_(t-1)'de başka eps verir): x_t' = {math.sqrt(ab) * x0h3 + math.sqrt(1 - ab) * 0.45:.6f}, "
      f"hata {abs(math.sqrt(ab) * x0h3 + math.sqrt(1 - ab) * 0.45 - xt):.6f}")
theta, theta_p = math.degrees(math.acos(math.sqrt(ab))), math.degrees(math.acos(math.sqrt(ap)))
print(f"açı gösterimi abar = cos^2(theta): theta_t = {theta:.4f} derece, theta_(t-1) = {theta_p:.4f} derece")
tau10, tau50 = zaman_dizisi(10), zaman_dizisi(50)
tauk = zaman_dizisi(10, "kare")
print(f"alt dizi S = 10 (doğrusal): {tau10[1:].tolist()}")
print(f"alt dizi S = 10 (kare): {tauk[1:].tolist()}")
print(f"alt dizi S = 50 (doğrusal): ilk 5 = {tau50[1:6].tolist()}, son = {tau50[-1]}")
print(f"S = 10 ilk adım 1000 -> 900: abar_1000 = {AB[1000]:.4e}, abar_900 = {AB[900]:.6f}; "
      f"katsayılar a0, ce, sg (eta = 0) = {tuple(round(v, 6) for v in adim_katsayilari(1000, 900, 0.0))}")
print(f"S = 10 son adım 100 -> 0: abar_100 = {AB[100]:.6f}; "
      f"eta = 1: a0, ce, sg = {tuple(round(v, 6) for v in adim_katsayilari(100, 0, 1.0))}")
