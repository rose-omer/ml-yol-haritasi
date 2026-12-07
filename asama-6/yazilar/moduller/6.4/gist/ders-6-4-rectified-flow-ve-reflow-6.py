class Damit(nn.Module):
    """Yalnız z0 alan ağ: tek adımlı model T(z0) = z0 + f(z0)."""

    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, z):
        return z + self.net(z)


def damit_egit(z0, z1, gen, adim=8000, B=1024, lr=2e-3):
    f = Damit()
    opt = torch.optim.AdamW(f.parameters(), lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adim)
    for i in range(adim):
        j = torch.randint(0, z0.shape[0], (B,), generator=gen)
        kayip = ((f(z0[j]) - z1[j]) ** 2).sum(1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        sch.step()
    f.eval()
    return f, kayip.item()
