class Blok(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class KucukUNet(nn.Module):
    """3 havuzlu, aynı dolgulu U-Net. skip=False: aynı ağ, atlamasız (kodlayıcı-çözücü)."""
    def __init__(self, cin=3, K=4, c=(16, 32, 64, 128), skip=True):
        super().__init__()
        self.skip = skip
        self.enc = nn.ModuleList([Blok(cin, c[0]), Blok(c[0], c[1]), Blok(c[1], c[2])])
        self.alt = Blok(c[2], c[3])
        self.yuk = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, stride=2), nn.ConvTranspose2d(c[2], c[1], 2, stride=2),
                                  nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        m = 2 if skip else 1
        self.dec = nn.ModuleList([Blok(m * c[2], c[2]), Blok(m * c[1], c[1]), Blok(m * c[0], c[0])])
        self.son = nn.Conv2d(c[0], K, 1)

    def forward(self, x):
        atla = []
        for e in self.enc:
            x = e(x); atla.append(x); x = F.max_pool2d(x, 2)
        x = self.alt(x)
        for yk, d, s in zip(self.yuk, self.dec, atla[::-1]):
            x = yk(x)
            x = d(torch.cat([s, x], 1) if self.skip else x)
        return self.son(x)
