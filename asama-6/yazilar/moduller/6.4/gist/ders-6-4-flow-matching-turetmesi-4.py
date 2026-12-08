def yol_ot(t, x1):
    return t * x1, 1 - (1 - SMIN_OT) * t


def yol_ve(t, x1):
    s = 1 - t
    return x1 + 0 * t, VMIN * (VMAX / VMIN) ** s


def yol_vp(t, x1):
    a = alfa_vp(1 - t)
    return a * x1, torch.sqrt(1 - a ** 2)


def u_gauss(yol, t, x, x1):
    """Denklem (15): u = sigma'/sigma (x - mu) + mu'; türevler otomatik."""
    t = torch.as_tensor(t, dtype=D)
    mu, sg = yol(t, x1)
    dsg = torch.autograd.functional.jacobian(lambda tt: yol(tt, x1)[1], t)
    dmu = torch.autograd.functional.jacobian(lambda tt: yol(tt, x1)[0], t)
    return dsg / sg * (x - mu) + dmu
