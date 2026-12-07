# ====================================================================== 4. skor, lambda(t)
baslik("4. Analitik skor ve sürekli zamanlı kayıp ağırlığı lambda(t)")
xs_ = np.array([[0.3, -1.2], [1.8, 2.4], [-2.0, 0.5]])
for t in (0.05, 0.5):
    sf = np.zeros_like(xs_)
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1e-5
        sf[:, j] = (ln_q(xs_ + e, t) - ln_q(xs_ - e, t)) / 2e-5
    print(f"t = {t}: en büyük |analitik skor - sonlu fark| = {np.abs(skor(xs_, t) - sf).max():.2e}")
print("DSM hedefi grad ln p_0t(x_t|x_0) = -(x_t - m x_0)/v = -eps/sqrt(v);  E||hedef||^2 = d/v  (d = 2)")
print(f"{'t':>8}{'v(t)':>12}{'d/v':>12}{'MC E||hedef||^2':>18}{'lambda=v: lambda E||.||^2':>28}")
for t in (0.001, 0.01, 0.1, 0.5, 1.0):
    z = rng.standard_normal((200000, 2))
    hedef = -z / math.sqrt(v_(t))
    mc = (hedef ** 2).sum(1).mean()
    print(f"{t:8.3f}{v_(t):12.6f}{2 / v_(t):12.4f}{mc:18.4f}{v_(t) * mc:28.4f}")
print(f"lambda = 1 ile en büyük/en küçük hedef enerjisi oranı (t = 0,001 ve t = 1): {v_(1.0) / v_(0.001):.1f}")
