@torch.no_grad()
def euler(m, x, n):
    """Euler, t = 0'dan 1'e n adım; n ağ çağrısı."""
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def rk4(m, x, n):
    h = 1.0 / n
    for k in range(n):
        t = k * h
        k1 = m(x, t)
        k2 = m(x + h / 2 * k1, t + h / 2)
        k3 = m(x + h / 2 * k2, t + h / 2)
        k4 = m(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


@torch.no_grad()
def duzluk(m, x0, n=40):
    """S(Z) = integral_0^1 E || (Z1 - Z0) - v(Z_t, t) ||^2 dt, RF (3); RK4 yörüngesi, yamuk kuralı."""
    h = 1.0 / n
    zs, vs = [x0], [m(x0, 0.0)]
    x = x0
    for k in range(n):
        t = k * h
        with torch.no_grad():
            k1 = m(x, t)
            k2 = m(x + h / 2 * k1, t + h / 2)
            k3 = m(x + h / 2 * k2, t + h / 2)
            k4 = m(x + h * k3, t + h)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            zs.append(x)
            vs.append(m(x, (k + 1) * h))
    d = zs[-1] - zs[0]
    ik = torch.stack([((v - d) ** 2).sum(1).mean() for v in vs]).double().cpu()
    maliyet = float((d ** 2).sum(1).mean())
    return float(torch.trapezoid(ik, dx=h)), maliyet
