def sifir_conv(c_gir, c_cik, sifir=True):
    z = nn.Conv2d(c_gir, c_cik, 1)
    if sifir:
        nn.init.zeros_(z.weight)
        nn.init.zeros_(z.bias)
    else:
        nn.init.normal_(z.weight, std=0.1)
        nn.init.zeros_(z.bias)
    return z


class Denetim(nn.Module):
    """ControlNet: taban kodlayıcısının eğitilebilir kopyası + kenar kodlayıcı E + sıfır evrişimler.
    Denklem (2): y_c = F(x) + Z2(F_c(x + Z1(E(c)))); her atlama çıktısı ve orta blok için ayrı Z2."""

    def __init__(self, taban, sifir=True):
        super().__init__()
        self.kopya = copy.deepcopy(taban)                  # kopya zaman ve etiket gömmesini de taşır; hepsi eğitilir
        for p in self.kopya.parameters():
            p.requires_grad_(True)
        self.kopya.yukari = nn.ModuleList()                # kod çözücü kopyalanmaz (makale: yalnız kodlayıcı + orta)
        self.kopya.cikis = nn.Identity()
        c0 = self.kopya.giris.out_channels
        self.E = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 32, 3, padding=1), nn.SiLU(),
                               nn.Conv2d(32, c0, 3, padding=1), nn.SiLU())          # Gauss (varsayılan) ilkleme
        self.z_giris = sifir_conv(c0, c0, sifir)           # Z1
        cih = self.kopya.giris.weight.device
        with torch.no_grad():
            h, atl = kodlayici(self.kopya, self.kopya.giris(torch.zeros(1, 1, 28, 28, device=cih)),
                               torch.zeros(1, self.kopya.zaman_mlp[-1].out_features, device=cih))
        self.z_atla = nn.ModuleList([sifir_conv(a.shape[1], a.shape[1], sifir) for a in atl])   # Z2, 6 atlama
        self.z_orta = sifir_conv(h.shape[1], h.shape[1], sifir)                                  # Z2, orta blok

    def forward(self, x, t, y, hint):
        e = gom(self.kopya, t, y)
        h = self.kopya.giris(x) + self.z_giris(self.E(hint))
        h, atl = kodlayici(self.kopya, h, e)
        return [z(a) for z, a in zip(self.z_atla, atl)], self.z_orta(h)

    def gruplar(self):
        return {"Z2 (atlama + orta)": list(self.z_atla.parameters()) + list(self.z_orta.parameters()),
                "Z1 (girdi)": list(self.z_giris.parameters()),
                "E (kenar kodlayıcı)": list(self.E.parameters()),
                "kopya (kodlayıcı)": [p for p in self.kopya.parameters() if p.requires_grad]}


def eps_denetimli(taban, dn, x, t, y, kosullar):
    """kosullar: [(hint, ağırlık), ...]; birden çok ControlNet çıktısı toplanır (makale §3.4)."""
    ek_atl, ek_orta = None, None
    if dn is not None:
        for hint, w in kosullar:
            if w == 0:
                continue
            a, o = dn(x, t, y, hint)
            a = [w * r for r in a]
            ek_atl = a if ek_atl is None else [p + q for p, q in zip(ek_atl, a)]
            ek_orta = w * o if ek_orta is None else ek_orta + w * o
    return ileri_taban(taban, x, t, y, ek_atl, ek_orta)
