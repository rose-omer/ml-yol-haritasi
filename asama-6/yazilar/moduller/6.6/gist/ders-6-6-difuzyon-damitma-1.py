def alf(t):
    return math.cos(0.5 * math.pi * t)


def sgf(t):
    return math.sin(0.5 * math.pi * t)


def x0_1b(z, t):
    a, s = alf(t), sgf(t)
    return MU1 + a * S1 ** 2 / (a ** 2 * S1 ** 2 + s ** 2) * (z - a * MU1)


def ddim1(z, x, t, s):
    return alf(s) * x + sgf(s) / sgf(t) * (z - alf(t) * x)


t_, t1_, t2_ = 1.0, 0.75, 0.5
for ad, tt in (("t", t_), ("t'", t1_), ("t''", t2_)):
    print(f"{ad} = {tt}: alpha = {alf(tt):.6f}  sigma = {sgf(tt):.6f}")
z_t = 1.0
x_a = x0_1b(z_t, t_)
z_a = ddim1(z_t, x_a, t_, t1_)
x_b = x0_1b(z_a, t1_)
z_b = ddim1(z_a, x_b, t1_, t2_)
oran = sgf(t2_) / sgf(t_)
pay = z_b - oran * z_t
payda = alf(t2_) - oran * alf(t_)
x_t = pay / payda
print(f"z_t = {z_t}  x^(z_t) = {x_a:.6f}  z_t' = {z_a:.6f}  x^(z_t') = {x_b:.6f}  z_t'' = {z_b:.6f}")
print(f"sigma''/sigma = {oran:.6f}  pay = {pay:.6f}  payda = {payda:.6f}  x~ = {x_t:.6f}")
print(f"payda kapalı biçim sin(pi/(2N))/sigma_t (N = 2) = {math.sin(math.pi / 4) / sgf(t_):.6f}")
z_ogr = ddim1(z_t, x_t, t_, t2_)
print(f"öğrenci tek adım z~_t'' = {z_ogr:.6f}  öğretmen iki adım z_t'' = {z_b:.6f}  fark = {abs(z_ogr - z_b):.2e}")
print(f"öğretmenin t = 1'deki tahmini x^(z_t) = {x_a:.6f}; hedef x~ = {x_t:.6f} (veri ortalaması {MU1})")
v_t = (alf(t_) * z_t - x_t) / sgf(t_)
print(f"v hedefi v~ = (alpha z - x~)/sigma = {v_t:.6f}")
