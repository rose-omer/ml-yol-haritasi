# ====================================================================== 6. Tweedie
baslik("6. Tweedie formülü ve gürültü-skor eşitliği")
ab = 0.64
sab, s1ab = math.sqrt(ab), math.sqrt(1 - ab)
print(f"abar = {ab}: sqrt(abar) = {sab}, sqrt(1-abar) = {s1ab}")
print("Rademacher verisi x0 = ±1 (olasılık 1/2), x_t = 0.5:")
xt_ = 0.5
mk = np.array([-sab, sab])
lw = -(xt_ - mk) ** 2 / (2 * (1 - ab))
w = np.exp(lw)
print(f"  ham ağırlıklar exp(-(x_t-m_k)^2/(2(1-abar))) = {w}  toplam = {w.sum():.6f}")
w = w / w.sum()
print(f"  sonsal ağırlıklar P(x0=-1|x_t), P(x0=+1|x_t) = {w}")
ex0 = w[1] - w[0]
print(f"  E[x0|x_t] = {ex0:.6f}   tanh(sqrt(abar) x_t/(1-abar)) = {math.tanh(sab * xt_ / (1 - ab)):.6f}")
skor = float(np.sum(w * (-(xt_ - mk) / (1 - ab))))
print(f"  skor grad ln q(x_t) = sum_k w_k (-(x_t-m_k)/(1-abar)) = {skor:.6f}")
print(f"  Tweedie (x_t + (1-abar) skor)/sqrt(abar) = {(xt_ + (1 - ab) * skor) / sab:.6f}")
e_eps = (xt_ - sab * ex0) / s1ab
print(f"  E[eps|x_t] = (x_t - sqrt(abar) E[x0|x_t])/sqrt(1-abar) = {e_eps:.6f};  -E[eps|x_t]/sqrt(1-abar) = {-e_eps / s1ab:.6f}")
# sayısal skor: q(x_t) logaritmasının sonlu farkı
def ln_q(x):
    return float(np.log(np.sum(0.5 * np.exp(-(x - mk) ** 2 / (2 * (1 - ab))) / math.sqrt(2 * math.pi * (1 - ab)))))
hh = 1e-5
print(f"  sonlu fark d/dx ln q(x_t) = {(ln_q(xt_ + hh) - ln_q(xt_ - hh)) / (2 * hh):.6f}")
# Monte Carlo
N = 4_000_000
x0s = rng.choice([-1.0, 1.0], N)
ep = rng.standard_normal(N)
xts = sab * x0s + s1ab * ep
dar = np.abs(xts - xt_) < 0.005
print(f"  Monte Carlo (|x_t-0.5|<0.005, n={dar.sum()}): E[x0|x_t] = {x0s[dar].mean():.4f}, E[eps|x_t] = {ep[dar].mean():.4f}")
print("Elle örnek: N(0,1) verisi, x_t = 1: E[x0|x_t] = sqrt(abar) x_t =", sab, "; formül (1 + 0.36*(-1))/0.8 =", (1 - 0.36) / 0.8)
