class VideoModel(nn.Module):
    """kip: 'kare' (zamansal blok yok), 'ayrik' (uzay bloğu + zaman bloğu), 'tam' (tüm tokenlar üzerinde 2M blok)."""

    def __init__(self, kip, d=D, bas=BAS, m=M):
        super().__init__()
        self.kip, self.d = kip, d
        self.pos_girise = False                              # yalnız hata gösterimi için: konumu artık akışa ekle
        self.h = KENAR // YAMA
        self.S = self.h * self.h
        self.giris = nn.Linear(YAMA * YAMA, d)
        self.register_buffer("pos_s", torch.tensor(sincos_2d(d, self.h), dtype=torch.float32))
        self.register_buffer("pos_t", torch.tensor(sincos_1d(d, np.arange(NF)), dtype=torch.float32))
        self.zaman = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.uzay = nn.ModuleList([DiTBlok(d, bas, "adaln_sifir") for _ in range(m if kip != "tam" else 2 * m)])
        self.zblok = nn.ModuleList([DiTBlok(d, bas, "adaln_sifir") for _ in range(m)]) if kip == "ayrik" else nn.ModuleList()
        self.cik_n = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.cik = nn.Linear(d, YAMA * YAMA)
        self.register_buffer("omega", torch.tensor(1.0 / 10000 ** (np.arange(d // 2) / (d / 2.0)), dtype=torch.float32))
        self.baslat()

    def baslat(self):
        """Ders 0020'deki DiT ilklemesi: xavier, sapma 0, adaLN-Zero kapıları (satır 2 ve 5) 0, son katman 0."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.zaman[0].weight, std=0.02)
        nn.init.normal_(self.zaman[2].weight, std=0.02)
        for b in list(self.uzay) + list(self.zblok):
            d = b.mod[1].weight.shape[1]
            for a in (2, 5):
                nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
                nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.cik.weight)
        nn.init.zeros_(self.cik.bias)

    def forward(self, x, t):                                # x: (B, F, H, W); t: (B,)
        B, Fk = x.shape[:2]
        z = yamala(x.reshape(B * Fk, 1, KENAR, KENAR), YAMA)          # (B F, S, p^2)
        z = self.giris(z) + self.pos_s
        z = rearrange(z, "(b f) s d -> b f s d", b=B)
        if self.kip == "tam" or self.pos_girise:
            z = z + self.pos_t[None, :, None, :]
        a = (1000.0 * t)[:, None] * self.omega[None]
        c = self.zaman(torch.cat([torch.sin(a), torch.cos(a)], dim=1))
        if self.kip == "tam":
            z = rearrange(z, "b f s d -> b (f s) d")
            for blok in self.uzay:
                z = blok(z, c)
            z = rearrange(z, "b (f s) d -> b f s d", f=Fk)
        else:
            cf, cs = c.repeat_interleave(Fk, 0), c.repeat_interleave(self.S, 0)
            for i, blok in enumerate(self.uzay):
                zf = blok(rearrange(z, "b f s d -> (b f) s d"), cf)
                z = rearrange(zf, "(b f) s d -> b f s d", b=B)
                if self.kip == "ayrik":
                    # zamansal konum yalnız bu bloğun girdisine eklenir, artık akışa girmez (şişirme kimliği bozulmasın)
                    pe = self.pos_t[None, :, None, :].expand(B, Fk, self.S, self.d)
                    zt = self.zblok[i](rearrange(z + pe, "b f s d -> (b s) f d"), cs)
                    z = rearrange(zt, "(b s) f d -> b f s d", b=B) - pe
        z = self.cik(self.cik_n(rearrange(z, "b f s d -> (b f) s d")))
        return yama_geri(z, YAMA, 1).reshape(B, Fk, KENAR, KENAR)
