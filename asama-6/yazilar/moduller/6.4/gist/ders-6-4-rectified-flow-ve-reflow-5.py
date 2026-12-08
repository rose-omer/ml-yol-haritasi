@torch.no_grad()
def akit(m, x, n=50, bitis=1.0):
    """RK4 ile dx/dt = v(x,t), t = 0'dan `bitis`e (n adım, 4n ağ çağrısı)."""
    return rk4(lambda t, z: m(z, t), x, 0.0, bitis, n)


@torch.no_grad()
def euler(m, x, n):
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def yorunge(m, x, n=40):
    """Euler değil RK4 ile n adımda yörünge: t_k düğümlerinde (z_k, v(z_k, t_k))."""
    h = 1.0 / n
    zs, vs = [x], [m(x, 0.0)]
    for k in range(n):
        x = rk4(lambda t, z: m(z, t), x, k * h, (k + 1) * h, 1)
        zs.append(x)
        vs.append(m(x, (k + 1) * h))
    return torch.stack(zs), torch.stack(vs)


def duzluk(m, x0, n=40):
    """S(Z) = integral_0^1 E | (Z1 - Z0) - v(Z_t, t) |^2 dt, denklem (3); yamuk kuralı."""
    zs, vs = yorunge(m, x0, n)
    d = zs[-1] - zs[0]
    ik = ((vs - d) ** 2).sum(2).mean(1)
    return float(torch.trapezoid(ik, dx=1.0 / n))
