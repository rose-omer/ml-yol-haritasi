def mesafe(a, b, tur):
    """d(x, y): 'l2' = ||x - y||^2; 'ph' = Pseudo-Huber sqrt(||x - y||^2 + c^2) - c (c = 0,03)."""
    q = ((a - b) ** 2).sum(1)
    if tur == "l2":
        return q
    c = 0.03
    return torch.sqrt(q + c * c) - c


def N_of_k(k, Kt, s0=2, s1=150):
    return math.ceil(math.sqrt(k / Kt * ((s1 + 1) ** 2 - s0 ** 2) + s0 ** 2) - 1) + 1


def mu_of_k(k, Kt, mu0=0.9, s0=2):
    return math.exp(s0 * math.log(mu0) / N_of_k(k, Kt))


@torch.no_grad()
def cm_ornekle(f, z, taus, g):
    """Algoritma 1: x <- f(x_T, T); her tau için x <- f(x + sqrt(tau^2 - eps^2) z, tau)."""
    x = f(z * TMAX, torch.tensor(TMAX))
    for tau in taus:
        x = f(x + math.sqrt(tau ** 2 - EPS ** 2) * torch.randn(x.shape, generator=g), torch.tensor(float(tau)))
    return x


def egit(mod, adim, N=18, k_atla=1, mu=0.95, takvim=False, d="l2", lr=1e-3, tohum=0, kayit=None, bs=512):
    """mod: 'cd' (Euler öğretmenli, makale Alg. 2) ya da 'ct' (öğretmensiz, Alg. 3)."""
    torch.manual_seed(tohum)
    on = CM()
    hedef = copy.deepcopy(on)
    for p in hedef.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(on.parameters(), lr=lr)
    son = 0.0
    izlek = []
    for it in range(adim):
        for gp in opt.param_groups:
            gp["lr"] = lr * (1 - it / adim)
        Nk = N_of_k(it, adim) if takvim else N
        muk = mu_of_k(it, adim) if takvim else mu
        ts = karras(Nk)
        n = torch.randint(0, Nk - k_atla, (bs,))                  # 0-tabanlı: t_n = ts[n], t_{n+k} = ts[n+k]
        x, _ = veri(bs)
        z = torch.randn(bs, 2)
        t_hi, t_lo = ts[n + k_atla], ts[n]
        if mod == "cd":
            xhi = x + t_hi[:, None] * z
            with torch.no_grad():
                xhat = xhi + (t_lo - t_hi)[:, None] * pf_hiz(xhi, t_hi)          # Euler (6), k adım tek solver adımı
                tgt = hedef(xhat, t_lo)
        else:
            xhi = x + t_hi[:, None] * z
            with torch.no_grad():
                tgt = hedef(x + t_lo[:, None] * z, t_lo)
        kayip = mesafe(on(xhi, t_hi), tgt, d).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        with torch.no_grad():
            for pt, po in zip(hedef.parameters(), on.parameters()):
                pt.mul_(muk).add_(po, alpha=1 - muk)
        son = kayip.item()
        if kayit is not None and (it + 1) % kayit[0] == 0:
            xs = cm_ornekle(on, Z_VA, [], torch.Generator().manual_seed(1))
            izlek.append((it + 1, sw1(xs, X_VA)))
    return on, son, izlek
