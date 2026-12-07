# ====================================================================== 1. DDPM -> VP-SDE
baslik("1. DDPM zinciri ve VP-SDE geçiş çekirdeği (makale (22)-(25), (33))")
beta_d, alfa_d, abar_d = d9.takvim(1000)
beta_d, abar_d = beta_d.numpy(), abar_d.numpy()
ti = np.arange(1, 1001) / 1000
print("Ders 0009 takvimi (T = 1000) ile VP-SDE (beta_min = 0,1; beta_max = 20) karşılaştırması")
print(f"{'i':>5}{'t=i/N':>8}{'sqrt(abar_i)':>14}{'m(t)':>12}{'1-abar_i':>12}{'v(t)':>12}{'sum beta_j':>12}{'B(t)':>10}")
for i in (1, 100, 250, 500, 750, 1000):
    t = i / 1000
    print(f"{i:5d}{t:8.3f}{math.sqrt(abar_d[i-1]):14.6f}{m_(t):12.6f}{1-abar_d[i-1]:12.6f}{v_(t):12.6f}"
          f"{beta_d[:i].sum():12.5f}{Bint(t):10.5f}")
print(f"en büyük |sqrt(abar_i) - m(t_i)| = {np.abs(np.sqrt(abar_d) - m_(ti)).max():.6f}")
print(f"en büyük |(1-abar_i) - v(t_i)|   = {np.abs((1 - abar_d) - v_(ti)).max():.6f}")
print("N -> sonsuz: beta_i = barbeta_i / N, barbeta_i = 0,1 + (i-1)/(N-1) (20 - 0,1)  (makale (23))")
print(f"{'N':>8}{'maks|sqrt(abar_i)-m(t_i)|':>28}{'maks|(1-abar_i)-v(t_i)|':>26}")
for N in (100, 1000, 10000, 100000):
    bb = (BMIN + (np.arange(N)) / (N - 1) * (BMAX - BMIN)) / N
    ab = np.cumprod(1 - bb)
    tt = np.arange(1, N + 1) / N
    print(f"{N:8d}{np.abs(np.sqrt(ab) - m_(tt)).max():28.6f}{np.abs((1 - ab) - v_(tt)).max():26.6f}")
