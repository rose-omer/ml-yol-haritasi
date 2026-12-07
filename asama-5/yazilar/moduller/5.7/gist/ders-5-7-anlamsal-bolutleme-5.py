class ASPP(nn.Module):
    def __init__(self, cin=2048, c=256, oranlar=(6, 12, 18)):
        super().__init__()
        def blok(k, r):
            return nn.Sequential(nn.Conv2d(cin, c, k, padding=0 if k == 1 else r, dilation=r, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.kollar = nn.ModuleList([blok(1, 1)] + [blok(3, r) for r in oranlar])
        self.havuz = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.proje = nn.Sequential(nn.Conv2d(c * (len(oranlar) + 2), c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x):
        cik = [k(x) for k in self.kollar]
        g = F.interpolate(self.havuz(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.proje(torch.cat(cik + [g], 1))
