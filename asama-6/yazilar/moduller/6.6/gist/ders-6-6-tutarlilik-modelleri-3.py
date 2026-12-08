def ozellik(t, kuvvet=5):
    c = 0.25 * torch.log(t)
    fr = (2.0 ** torch.arange(kuvvet)) * math.pi
    return torch.cat([c[:, None], torch.sin(c[:, None] * fr), torch.cos(c[:, None] * fr)], 1)


class CM(nn.Module):
    """f_theta(x, t) = c_skip(t) x + c_out(t) F_theta(c_in x, t)   (makale (5), Ek C)."""

    def __init__(self, h=128, L=3):
        super().__init__()
        kat, g = [], 2 + 11
        for _ in range(L):
            kat += [nn.Linear(g, h), nn.SiLU()]
            g = h
        kat += [nn.Linear(h, 2)]
        self.F = nn.Sequential(*kat)

    def forward(self, x, t):
        t = t.expand(x.shape[0]) if t.dim() == 0 else t
        cin = 1.0 / torch.sqrt(t ** 2 + SIGD ** 2)
        Fv = self.F(torch.cat([x * cin[:, None], ozellik(t)], 1))
        return c_skip(t)[:, None] * x + c_out(t)[:, None] * Fv
