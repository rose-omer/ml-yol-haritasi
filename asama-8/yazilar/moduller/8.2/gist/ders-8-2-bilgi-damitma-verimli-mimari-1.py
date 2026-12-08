class UIB(nn.Module):
    """MobileNetV4 evrensel ters darboğaz: [isteğe bağlı başlangıç DW] -> 1x1 genişlet ->
    [isteğe bağlı orta DW] -> 1x1 izdüşüm. Adım: orta DW varsa onda, yoksa başlangıç DW'de."""

    def __init__(self, c_in, c_out, genis, k_bas=None, k_orta=None, adim=1):
        super().__init__()
        c_ara = c_in * genis
        kat = []
        if k_bas:
            s = adim if not k_orta else 1
            kat += [nn.Conv2d(c_in, c_in, k_bas, s, k_bas // 2, groups=c_in, bias=False),
                    nn.BatchNorm2d(c_in)]                     # başlangıç DW: aktivasyon yok
        kat += [nn.Conv2d(c_in, c_ara, 1, bias=False), nn.BatchNorm2d(c_ara), nn.ReLU(inplace=True)]
        if k_orta:
            kat += [nn.Conv2d(c_ara, c_ara, k_orta, adim, k_orta // 2, groups=c_ara, bias=False),
                    nn.BatchNorm2d(c_ara), nn.ReLU(inplace=True)]
        kat += [nn.Conv2d(c_ara, c_out, 1, bias=False), nn.BatchNorm2d(c_out)]
        self.govde = nn.Sequential(*kat)
        self.artik = adim == 1 and c_in == c_out

    def forward(self, x):
        y = self.govde(x)
        return x + y if self.artik else y
