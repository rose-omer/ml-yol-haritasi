def modulate(x, kaydir, olcek):
    """adaLN: x (B, T, d); kaydir ve olcek (B, d): x (1 + olcek) + kaydir."""
    return x * (1 + olcek[:, None]) + kaydir[:, None]


class Dikkat(nn.Module):
    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.qkv = nn.Linear(d, 3 * d)
        self.cik = nn.Linear(d, d)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cik(o.transpose(1, 2).reshape(B, T, d))


class CaprazDikkat(nn.Module):
    """Sorgu görüntü tokenlarından; anahtar ve değer koşul dizisinden (t ve sınıf gömmesi, M = 2)."""

    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.cik = nn.Linear(d, d)

    def forward(self, x, c):
        B, T, d = x.shape
        q = self.q(x).reshape(B, T, self.bas, d // self.bas).transpose(1, 2)
        k, v = self.kv(c).reshape(B, c.shape[1], 2, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cik(o.transpose(1, 2).reshape(B, T, d))


class DiTBlok(nn.Module):
    """tur: 'adaln_sifir' (adaLN-Zero), 'adaln', 'baglam_ici' (standart ön-normalizasyonlu blok), 'capraz'."""

    def __init__(self, d, bas, tur):
        super().__init__()
        self.tur = tur
        afin = tur in ("baglam_ici", "capraz")
        self.n1 = nn.LayerNorm(d, elementwise_affine=afin, eps=1e-6)
        self.n2 = nn.LayerNorm(d, elementwise_affine=afin, eps=1e-6)
        self.dikkat = Dikkat(d, bas)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        if tur == "adaln_sifir":
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        elif tur == "adaln":
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 4 * d))
        elif tur == "capraz":
            self.n3 = nn.LayerNorm(d, eps=1e-6)
            self.capraz = CaprazDikkat(d, bas)

    def forward(self, x, c, cs=None):
        """x: (B, T, d) görüntü tokenları; c: (B, d) = t gömmesi + sınıf gömmesi; cs: (B, 2, d) [t, sınıf] dizisi."""
        if self.tur == "adaln_sifir":
            k1, s1, g1, k2, s2, g2 = self.mod(c).chunk(6, dim=1)       # kaydır, ölçek, kapı (dikkat; MLP)
            x = x + g1[:, None] * self.dikkat(modulate(self.n1(x), k1, s1))
            x = x + g2[:, None] * self.mlp(modulate(self.n2(x), k2, s2))
        elif self.tur == "adaln":
            k1, s1, k2, s2 = self.mod(c).chunk(4, dim=1)
            x = x + self.dikkat(modulate(self.n1(x), k1, s1))
            x = x + self.mlp(modulate(self.n2(x), k2, s2))
        else:
            x = x + self.dikkat(self.n1(x))
            if self.tur == "capraz":
                x = x + self.capraz(self.n3(x), cs)
            x = x + self.mlp(self.n2(x))
        return x
