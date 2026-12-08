# ====================================================================== 2. Langevin 1B
baslik("2. Langevin: 1B standart Gauss, x <- (1 - eta/2) x + sqrt(eta) z")
for eta in (0.5, 0.1, 0.01):
    a = 1 - eta / 2
    v_dur = eta / (1 - a * a)
    print(f"eta = {eta:<5}: a = {a:.4f}  durağan varyans = eta/(1-a^2) = 1/(1-eta/4) = {v_dur:.6f}")
eta = 0.5
a = 1 - eta / 2
print("elle iz (eta = 0.5, x0 = 3 sabit):")
m, v = 3.0, 0.0
for n in range(1, 4):
    m, v = a * m, a * a * v + eta
    print(f"  adım {n}: ortalama = {m:.6f}  varyans = {v:.6f}")
N = 400000
for eta in (0.5, 0.1):
    x = np.full(N, 3.0)
    for _ in range(int(40 / eta)):
        x = (1 - eta / 2) * x + math.sqrt(eta) * rng.standard_normal(N)
    print(f"Monte Carlo (eta = {eta}, {int(40 / eta)} adım, N = {N}): ortalama = {x.mean(): .4f}, "
          f"varyans = {x.var():.4f}  (kuram {1 / (1 - eta / 4):.4f})")

# ====================================================================== 3. Hyvärinen
baslik("3. Hyvärinen: açık hedef = örtük hedef + sabit")
# 1B: p = N(0,1), s(x) = -a x
a_ = 0.5
x = rng.standard_normal(2_000_000)
s = -a_ * x
ds = -a_ * np.ones_like(x)
esm = 0.5 * np.mean((s - (-x)) ** 2)
ort = np.mean(ds + 0.5 * s ** 2)
sabit = 0.5 * np.mean(x ** 2)
print(f"1B, a = {a_}: ESM (açık) = {esm:.6f}  örtük = {ort:.6f}  sabit 0.5 E[(grad ln p)^2] = {sabit:.6f}")
print(f"  kuram: ESM = (1-a)^2/2 = {(1 - a_) ** 2 / 2:.6f}; örtük = -a + a^2/2 = {-a_ + a_ ** 2 / 2:.6f}")
# 2B: s(x) = -A x, p = N(0, I)
A = np.array([[2.0, 1.0], [0.0, 3.0]])
x = rng.standard_normal((2_000_000, 2))
s = -x @ A.T
iz = -np.trace(A)
ort = iz + 0.5 * np.mean(np.sum(s ** 2, axis=1))
esm = 0.5 * np.mean(np.sum((s + x) ** 2, axis=1))
print(f"2B, A = [[2,1],[0,3]]: tr(grad s) = {iz:.1f}; E||s||^2 = {np.mean(np.sum(s ** 2, axis=1)):.4f} (kuram ||A||_F^2 = 14)")
print(f"  örtük = {ort:.4f} (kuram 2)   ESM = {esm:.4f} (kuram 3)   fark = {esm - ort:.4f} (kuram 0.5 E||x||^2 = 1)")
