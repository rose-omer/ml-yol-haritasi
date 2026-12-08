@torch.no_grad()
def add_ornekle(S, z, adim, tohum=77):
    g = torch.Generator().manual_seed(tohum)
    izgara = {1: [1.0], 2: [1.0, 0.5], 4: [1.0, 0.75, 0.5, 0.25]}[adim]
    x = z
    for j, tau in enumerate(izgara):
        xh = xhat(S, x, torch.tensor(tau))
        if j + 1 < len(izgara):
            s = torch.tensor(izgara[j + 1])
            x = al(s) * xh + sg(s) * torch.randn(x.shape, generator=g)         # yeniden gürültüleme
    return xh


def add_egit(adv=True, dist=True, init="ogretmen", tohum=0, adim=int(2000 * HIZ), lam=None):
    lam = LAM if lam is None else lam
    torch.manual_seed(tohum)
    S = copy.deepcopy(OGRT) if init == "ogretmen" else Ag()
    for p in S.parameters():
        p.requires_grad_(True)
    D = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    og = torch.optim.Adam(S.parameters(), lr=2e-4)
    od = torch.optim.Adam(D.parameters(), lr=5e-4)
    for it in range(adim):
        x0, _ = veri(512)
        s = TAU[torch.randint(0, 4, (512,))]
        e = torch.randn(512, 2)
        xs = al(s)[:, None] * x0 + sg(s)[:, None] * e
        xh = xhat(S, xs, s)
        if adv:                                            # ayırıcı: menteşe kaybı (3) + R1
            x0r = x0.clone().requires_grad_(True)
            dr = D(x0r)
            r1 = torch.autograd.grad(dr.sum(), x0r, create_graph=True)[0].pow(2).sum(1).mean()
            kd = F.relu(1 - dr).mean() + F.relu(1 + D(xh.detach())).mean() + 1e-3 * r1
            od.zero_grad()
            kd.backward()
            od.step()
        kayip = xh.sum() * 0
        if adv:                                            # üretici: -D (2)
            kayip = kayip - D(xh).mean()
        if dist:                                           # skor damıtma (4): c(t) = alpha_t, d = kare öklid
            t = 0.02 + 0.96 * torch.rand(512)
            xht = al(t)[:, None] * xh.detach() + sg(t)[:, None] * torch.randn(512, 2)
            with torch.no_grad():
                hedef = xhat(OGRT, xht, t)
            kayip = kayip + lam * (al(t) * ((xh - hedef) ** 2).sum(1)).mean()
        og.zero_grad()
        kayip.backward()
        og.step()
    for p in S.parameters():
        p.requires_grad_(False)
    return S
