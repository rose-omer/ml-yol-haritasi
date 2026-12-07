class NeRF(nn.Module):
    """F_θ: (x, d) -> (c, σ). Makale: 8 katman × 256; burada 6 katman × 128, 3. katmanda atlama bağlantısı; σ yalnız x'e bağlı,
    renk 128 öznitelik + γ(d) -> 64 -> 3 (NeRF §3). L_x = L_d = 0: kodlamasız. yon=False: renk yönden bağımsız."""

    def __init__(self, Lx=10, Ld=4, gen=128, yon=True):
        super().__init__()
        self.Lx, self.Ld, self.yon = Lx, Ld, yon
        gx = 3 if Lx == 0 else 6 * Lx
        gd = (3 if Ld == 0 else 6 * Ld) if yon else 0
        self.k1 = nn.ModuleList([nn.Linear(gx, gen), nn.Linear(gen, gen), nn.Linear(gen, gen)])
        self.k2 = nn.ModuleList([nn.Linear(gen + gx, gen), nn.Linear(gen, gen), nn.Linear(gen, gen)])
        self.s = nn.Linear(gen, 1)
        self.oz = nn.Linear(gen, gen)
        self.r1 = nn.Linear(gen + gd, 64)
        self.r2 = nn.Linear(64, 3)

    def forward(self, x, d):
        xx = x / 1.5                                                 # [-1, 1]
        h0 = xx if self.Lx == 0 else kodla(xx, self.Lx)
        h = h0
        for l in self.k1:
            h = F.relu(l(h))
        h = torch.cat([h, h0], -1)
        for l in self.k2:
            h = F.relu(l(h))
        sigma = F.softplus(self.s(h) - 1.0)[..., 0]      # makale ReLU; ölü σ'yı önlemek için softplus(x - 1)
        z = self.oz(h)
        if self.yon:
            dd = d if self.Ld == 0 else kodla(d, self.Ld)
            z = torch.cat([z, dd], -1)
        c = torch.sigmoid(self.r2(F.relu(self.r1(z))))
        return c, sigma
