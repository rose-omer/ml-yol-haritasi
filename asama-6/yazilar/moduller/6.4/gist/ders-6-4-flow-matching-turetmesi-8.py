def u_div(m, x, t, z=None):
    """Hız ve diverjans. z None ise tam iz (d geri geçiş); değilse Hutchinson (1 geri geçiş)."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        u = m(x, t)
        if z is None:
            div = sum(torch.autograd.grad(u[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(x.shape[1]))
        else:
            div = (torch.autograd.grad((u * z).sum(), x)[0] * z).sum(1)
    return u.detach(), div.detach()


def ln_p1(m, x1, n=100, z=None):
    """ln p_1(x1) = ln p_0(x_0) - integral_0^1 div u_t dt; ODE geriye (tau = 1 - t) çözülür."""
    state = (x1, torch.zeros(x1.shape[0]))

    def f(tau, s):
        u, dv = u_div(m, s[0], 1.0 - tau, z)
        return (-u, dv)

    h = 1.0 / n
    tau = 0.0
    x, c = state
    for _ in range(n):
        k1 = f(tau, (x, c))
        k2 = f(tau + h / 2, (x + h / 2 * k1[0], c + h / 2 * k1[1]))
        k3 = f(tau + h / 2, (x + h / 2 * k2[0], c + h / 2 * k2[1]))
        k4 = f(tau + h, (x + h * k3[0], c + h * k3[1]))
        x = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        c = c + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        tau += h
    return -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi) - c
