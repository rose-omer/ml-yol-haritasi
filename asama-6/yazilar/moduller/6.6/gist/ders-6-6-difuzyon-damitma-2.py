def al(t):
    """alpha_t = cos(pi t / 2) (makale §4: kosinüs takvimi, sigma^2 = 1 - alpha^2)."""
    return torch.cos(0.5 * math.pi * t)


def sg(t):
    return torch.sin(0.5 * math.pi * t)


K, YARICAP, SD = 8, 2.0, 0.15           # halka üzerinde 8 Gauss, bileşen std = 0,15
ACI = 2 * math.pi * torch.arange(K) / K
MERKEZ = YARICAP * torch.stack([torch.cos(ACI), torch.sin(ACI)], 1)     # (K, 2)


def veri(n, g=None):
    k = torch.randint(0, K, (n,), generator=g)
    return MERKEZ[k] + SD * torch.randn(n, 2, generator=g), k


def x0_cozumlu(z, t):
    """Çözümlü E[x | z_t]: bileşen ağırlığı r_k ~ N(z; alpha mu_k, (alpha^2 s^2 + sigma^2) I)."""
    a, s = al(t), sg(t)
    v = a ** 2 * SD ** 2 + s ** 2
    d2 = ((z[:, None, :] - a * MERKEZ[None]) ** 2).sum(-1)               # (n, K)
    r = torch.softmax(-0.5 * d2 / v, dim=1)
    m = MERKEZ[None] + (a * SD ** 2 / v) * (z[:, None, :] - a * MERKEZ[None])
    return (r[..., None] * m).sum(1)


# ---------------------------------------------------------------- ağ: v-tahmini (makale §4)
class Ag(nn.Module):
    def __init__(self, ek=0, h=128, L=3):
        super().__init__()
        self.ek = ek
        girdi = 2 + 13 + ek
        kat = [nn.Linear(girdi, h), nn.SiLU()]
        for _ in range(L - 1):
            kat += [nn.Linear(h, h), nn.SiLU()]
        kat += [nn.Linear(h, 2)]
        self.f = nn.Sequential(*kat)

    def forward(self, z, t, ek=None):
        t = t.expand(z.shape[0]) if t.dim() == 0 else t
        fr = (2.0 ** torch.arange(6)) * math.pi
        te = torch.cat([t[:, None], torch.sin(t[:, None] * fr), torch.cos(t[:, None] * fr)], 1)
        girdi = [z, te] + ([ek] if ek is not None else [])
        return self.f(torch.cat(girdi, 1))


def x_of_v(z, t, v):
    """x^ = alpha z - sigma v (makale Ek D)."""
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    return al(t)[:, None] * z - sg(t)[:, None] * v


def v_of_x(z, t, x):
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    return (al(t)[:, None] * z - x) / sg(t)[:, None]


def xhat(model, z, t, ek=None):
    return x_of_v(z, t, model(z, t, ek))


def ddim_adim(z, x, t, s):
    """Makale (7): z_s = alpha_s x^ + sigma_s (z_t - alpha_t x^) / sigma_t."""
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    s = s.expand(z.shape[0]) if s.dim() == 0 else s
    return al(s)[:, None] * x + (sg(s) / sg(t))[:, None] * (z - al(t)[:, None] * x)


@torch.no_grad()
def ornekle(xf, z, N):
    """N adımlı DDIM; xf(z, t) -> x^. t = 1, (N-1)/N, ..., 1/N, sonra 0."""
    ts = torch.linspace(1, 0, N + 1)
    for i in range(N):
        z = ddim_adim(z, xf(z, ts[i]), ts[i], ts[i + 1])
    return z
