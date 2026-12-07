def fr13(t):
    fr = (2.0 ** torch.arange(6)) * math.pi
    return torch.cat([t[:, None], torch.sin(t[:, None] * fr), torch.cos(t[:, None] * fr)], 1)


class MF(nn.Module):
    """u_theta(z, r, t): ortalama hız ağı."""

    def __init__(self, h=128, L=3):
        super().__init__()
        kat, g = [], 2 + 13 + 13
        for _ in range(L):
            kat += [nn.Linear(g, h), nn.SiLU()]
            g = h
        kat += [nn.Linear(h, 2)]
        self.f = nn.Sequential(*kat)

    def forward(self, z, r, t):
        return self.f(torch.cat([z, fr13(r), fr13(t)], 1))


baslik("7b. MeanFlow eğitimi (2B halka), hedef torch.func.jvp ile; adaptif ağırlıkla ve ağırlıksız")
MF_ADIM = int(5000 * HIZ)


def mf_egit(p_agirlik, tohum=5):
    """Kayıp: w ||u - sg(u_hedef)||^2; w = 1 / (||.||^2 + 0,01)^p (p = 0: ağırlıksız)."""
    torch.manual_seed(tohum)
    net = MF()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for it in range(MF_ADIM):
        for gp in opt.param_groups:
            gp["lr"] = 1e-3 * (1 - it / MF_ADIM)
        bs = 1024
        x, _ = veri(bs)
        eps_ = torch.randn(bs, 2)
        a, b = torch.rand(bs), torch.rand(bs)
        t = torch.maximum(a, b)
        r = torch.minimum(a, b)
        esit = torch.rand(bs) < 0.25                  # %25 örnekte r = t (akış eşleme)
        r = torch.where(esit, t, r)
        zt = (1 - t)[:, None] * x + t[:, None] * eps_
        v = eps_ - x
        u, dudt = jvp(lambda z_, r_, t_in: net(z_, r_, t_in), (zt, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        hedef_u = (v - (t - r)[:, None] * dudt).detach()
        d2 = ((u - hedef_u) ** 2).sum(1)
        w = 1.0 / (d2.detach() + 0.01) ** p_agirlik
        kayip = (w * d2).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if it in (0, MF_ADIM // 2, MF_ADIM - 1):
            print(f"  p = {p_agirlik}: adım {it:5d}  ağırlıksız kayıp {d2.mean().item():.4f}  ağırlıklı kayıp {kayip.item():.4f}")
    return net


@torch.no_grad()
def mf_ornekle(net, z, N, ortalama=True):
    """z_1 = gürültü; N adımda t = 1 -> 0. ortalama=False: u(z, t, t) = v ile Euler (akış eşleme)."""
    ts = torch.linspace(1, 0, N + 1)
    for i in range(N):
        t, r = ts[i], ts[i + 1]
        tb, rb = t.expand(z.shape[0]), r.expand(z.shape[0])
        z = z - (t - r) * (net(z, rb, tb) if ortalama else net(z, tb, tb))
    return z
