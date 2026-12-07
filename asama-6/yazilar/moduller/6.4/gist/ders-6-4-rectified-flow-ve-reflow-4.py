def egit(model, ornekle, tornekle, gen, adim=8000, B=1024, lr=2e-3):
    """Rectified flow kaybı (1): E | (x1 - x0) - v(t x1 + (1-t) x0, t) |^2. Son 500 adımın kayıp ortalamasını verir."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adim)
    son = []
    for i in range(1, adim + 1):
        x0, x1 = ornekle(B, gen)
        t = tornekle(B, gen)
        xt = t * x1 + (1 - t) * x0
        kayip = ((model(xt, t) - (x1 - x0)) ** 2).sum(1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        sch.step()
        if i > adim - 500:
            son.append(kayip.item())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return float(np.mean(son))


def bagimsiz(B, gen):
    return torch.randn(B, 2, generator=gen), d5.iki_ay(B, gen=gen)


def cift_havuzu(z0, z1):
    def ornekle(B, gen):
        i = torch.randint(0, z0.shape[0], (B,), generator=gen)
        return z0[i], z1[i]
    return ornekle


def duzgun_t(B, gen):
    return torch.rand(B, 1, generator=gen)


def logit_normal_t(B, gen):
    return torch.sigmoid(torch.randn(B, 1, generator=gen))
