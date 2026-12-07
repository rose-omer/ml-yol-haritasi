class HizAgi(nn.Module):
    """v(x, t): 16 boyutlu gizil için artık MLP. t in [0, 1]; gömme 1000 t ile (Ders 0009 sinüs gömmesi)."""

    def __init__(self, d=GIZIL, h=512, derinlik=4, d_zaman=128):
        super().__init__()
        self.d_zaman = d_zaman
        self.zaman = nn.Sequential(nn.Linear(d_zaman, h), nn.SiLU(), nn.Linear(h, h))
        self.giris = nn.Linear(d, h)
        self.bloklar = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(derinlik)])
        self.cikis = nn.Linear(h, d)
        nn.init.zeros_(self.cikis.weight)
        nn.init.zeros_(self.cikis.bias)

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0],), float(t), device=x.device)
        te = self.zaman(d9.zaman_gommesi(1000.0 * t.reshape(-1), self.d_zaman))
        h = self.giris(x)
        for b in self.bloklar:
            h = h + b(h + te)
        return self.cikis(h)
