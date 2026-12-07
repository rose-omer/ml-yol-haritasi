class SonKatman(nn.Module):
    """Son katman: (uyarlanır) LayerNorm, her tokenı p*p*c_out sayıya doğrusal çözer."""

    def __init__(self, d, p, c_out, uyarlanir):
        super().__init__()
        self.uyarlanir = uyarlanir
        self.norm = nn.LayerNorm(d, elementwise_affine=not uyarlanir, eps=1e-6)
        self.lin = nn.Linear(d, p * p * c_out)
        if uyarlanir:
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))

    def forward(self, x, c):
        if self.uyarlanir:
            k, s = self.mod(c).chunk(2, dim=1)
            x = modulate(self.norm(x), k, s)
        else:
            x = self.norm(x)
        return self.lin(x)


class DiT(nn.Module):
    def __init__(self, I=I_GIZIL, C=C_GIZIL, p=1, d=128, derinlik=4, bas=4, tur="adaln_sifir",
                 sigma_ogren=False, n_sinif=10):
        super().__init__()
        assert I % p == 0 and d % 4 == 0
        self.I, self.C, self.p, self.tur, self.n_sinif = I, C, p, tur, n_sinif
        self.c_out = 2 * C if sigma_ogren else C
        self.yama = nn.Linear(p * p * C, d)                                   # yama gömmesi = doğrusal katman
        self.register_buffer("pos", torch.tensor(sincos_2d(d, I // p), dtype=torch.float32)[None])
        self.t_gom = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.y_gom = nn.Embedding(n_sinif + 1, d)                             # son indeks: boş sınıf
        self.bloklar = nn.ModuleList([DiTBlok(d, bas, tur) for _ in range(derinlik)])
        self.son = SonKatman(d, p, self.c_out, tur in ("adaln_sifir", "adaln"))
        self.baslat()

    def baslat(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.y_gom.weight, std=0.02)
        nn.init.normal_(self.t_gom[0].weight, std=0.02)
        nn.init.normal_(self.t_gom[2].weight, std=0.02)
        if self.tur == "adaln_sifir":                 # kapı (alfa) satırları sıfır: blok başta kimlik
            for b in self.bloklar:
                d = b.mod[1].weight.shape[1]
                for a in (2, 5):
                    nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
                    nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.son.lin.weight)           # makale §4: son doğrusal katman sıfır
        nn.init.zeros_(self.son.lin.bias)

    def gomme(self, t, y):
        te = self.t_gom(d9.zaman_gommesi(1000.0 * t, 256))
        return te, self.y_gom(y)

    def forward(self, z, t, y):
        """z: (B, C, I, I); t in [0, 1]: (B,); y: (B,) sınıf (n_sinif = boş). Çıktı (B, c_out, I, I)."""
        x = self.yama(yamala(z, self.p)) + self.pos
        te, ye = self.gomme(t, y)
        c = te + ye
        T = x.shape[1]
        if self.tur == "baglam_ici":                  # t ve sınıf, dizinin sonuna iki ek token
            x = torch.cat([x, te[:, None], ye[:, None]], dim=1)
        cs = torch.stack([te, ye], dim=1) if self.tur == "capraz" else None
        for b in self.bloklar:
            x = b(x, c, cs)
        x = self.son(x[:, :T], c)
        return yama_geri(x, self.p, self.c_out)
