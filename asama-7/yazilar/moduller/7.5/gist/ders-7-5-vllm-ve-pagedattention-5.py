import math
t0, a, cp = 31.48, 0.051, 0.0118
nd, p, T = 20, 4000, 256
print(t0 + a * nd + cp * p)
kalan, toplam = T - nd, 0.0
while p > 0:
    k = min(kalan, p)
    toplam += t0 + a * nd + cp * k
    p -= k
print(t0 + a * nd + cp * kalan, toplam)
