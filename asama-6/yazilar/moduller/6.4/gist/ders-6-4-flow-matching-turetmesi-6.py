class HizAgi(nn.Module):
    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0], 1), float(t))
        return self.net(torch.cat([x, t.reshape(-1, 1)], 1))


torch.manual_seed(0)
gen = torch.Generator().manual_seed(0)
model = HizAgi()
ADIM, B = 8000, 1024
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM)
print(f"parametre sayısı = {sum(p.numel() for p in model.parameters())}   adım = {ADIM}   batch = {B}")
ort = 0.0
for adim in range(1, ADIM + 1):
    x1 = d5.iki_ay(B, gen=gen)
    x0 = torch.randn(B, 2, generator=gen)
    t = torch.rand(B, 1, generator=gen)
    xt = (1 - (1 - SMIN) * t) * x0 + t * x1                 # psi_t(x0), denklem (22)
    hedef = x1 - (1 - SMIN) * x0                            # denklem (23)
    kayip = ((model(xt, t) - hedef) ** 2).sum(1).mean()
    opt.zero_grad()
    kayip.backward()
    opt.step()
    sch.step()
    ort = 0.98 * ort + 0.02 * kayip.item() if adim > 1 else kayip.item()
    if adim % 1000 == 0:
        print(f"adım {adim:5d}  CFM kaybı (üstel ort.) {ort:.4f}")
