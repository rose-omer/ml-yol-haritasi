# ====================================================================== 2. ileri SDE momentleri
baslik("2. İleri SDE: Euler-Maruyama momentleri; VP varyansı korur, VE patlatır")
rng = np.random.default_rng(0)


def em_momentler(x0m, x0v, N, t_son):
    """VP-SDE'nin Euler-Maruyama özyinelemesi: ortalama ve varyans (tam, Monte Carlo yok)."""
    dt = t_son / N
    mu_, va_ = x0m, x0v
    for k in range(N):
        b = beta(k * dt)
        a = 1 - 0.5 * b * dt
        mu_, va_ = a * mu_, a * a * va_ + b * dt
    return mu_, va_


print("Veri tek nokta x0 = 2 (varyans 0). t = 0,5 için kapalı biçim: ortalama m(t) x0, varyans v(t)")
print(f"  kapalı biçim: ortalama = {m_(0.5) * 2:.6f}, varyans = {v_(0.5):.6f}")
print(f"{'N':>6}{'EM ortalama':>14}{'EM varyans':>13}{'|ort hata|':>13}{'|var hata|':>13}")
for N in (10, 20, 50, 100, 1000, 10000):
    mu_, va_ = em_momentler(2.0, 0.0, N, 0.5)
    print(f"{N:6d}{mu_:14.6f}{va_:13.6f}{abs(mu_ - m_(0.5) * 2):13.6f}{abs(va_ - v_(0.5)):13.6f}")
# Monte Carlo ile özyinelemenin kendisini doğrula (N = 1000, 400000 yol)
n = 400000
x = np.full(n, 2.0)
dt = 0.5 / 1000
for k in range(1000):
    b = beta(k * dt)
    x = x - 0.5 * b * x * dt + math.sqrt(b * dt) * rng.standard_normal(n)
mu_, va_ = em_momentler(2.0, 0.0, 1000, 0.5)
print(f"Monte Carlo (N = 1000, 400000 yol): ortalama = {x.mean():.4f} (özyineleme {mu_:.4f}); "
      f"varyans = {x.var():.4f} (özyineleme {va_:.4f})")

print("\nVP varyansı (makale (26)): Sigma(t) = 1 + exp(-B(t)) (Sigma(0) - 1)")
print(f"{'veri varyansı':>14}{'t=0,1':>10}{'t=0,5':>10}{'t=1':>10}")
for s0v in (0.0, 0.25, 1.0, 4.0):
    print(f"{s0v:14.2f}" + "".join(f"{1 + np.exp(-Bint(t)) * (s0v - 1):10.4f}" for t in (0.1, 0.5, 1.0)))
print("  Euler-Maruyama özyinelemesi (N = 1000), veri varyansı 0,25, t = 0,5: ",
      f"{em_momentler(0.0, 0.25, 1000, 0.5)[1]:.4f}")

SMIN, SMAX = 0.01, 50.0
lr = math.log(SMAX / SMIN)


def sig(t):
    return SMIN * (SMAX / SMIN) ** t


print(f"\nVE-SDE (makale (30)): sigma(t) = {SMIN} ({SMAX}/{SMIN})^t; g^2 = 2 ln({SMAX/SMIN:.0f}) sigma^2(t)")
print(f"{'t':>6}{'sigma^2(t) - sigma_min^2':>26}{'EM varyans (N=1000)':>22}{'EM varyans (N=100)':>20}")
for tt in (0.25, 0.5, 0.75, 1.0):
    out = []
    for N in (1000, 100):
        dt = tt / N
        va_ = 0.0
        for k in range(N):
            va_ += 2 * lr * sig(k * dt) ** 2 * dt
        out.append(va_)
    print(f"{tt:6.2f}{sig(tt) ** 2 - SMIN ** 2:26.4f}{out[0]:22.4f}{out[1]:20.4f}")
