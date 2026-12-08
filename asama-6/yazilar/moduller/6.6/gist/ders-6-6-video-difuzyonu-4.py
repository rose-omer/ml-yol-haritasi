class Nedensel3B(nn.Module):
    """Zamanda yalnız geçmişe bakan 3B evrişim: zamanda sola kt - 1 sıfır dolgu; uzayda 'same'."""

    def __init__(self, cin, cout, kt, st, sh, nedensel=True):
        super().__init__()
        self.kt, self.nedensel = kt, nedensel
        self.conv = nn.Conv3d(cin, cout, (kt, 3, 3), stride=(st, sh, sh), padding=(0, 1, 1))

    def forward(self, x):                                  # x: (B, C, F, H, W)
        if self.nedensel:
            x = F.pad(x, (0, 0, 0, 0, self.kt - 1, 0))
        else:
            sol = (self.kt - 1) // 2
            x = F.pad(x, (0, 0, 0, 0, sol, self.kt - 1 - sol))
        return self.conv(x)


def kodlayici(nedensel=True):
    return nn.Sequential(
        Nedensel3B(1, 8, 3, 2, 2, nedensel), nn.SiLU(),
        Nedensel3B(8, 16, 3, 2, 2, nedensel), nn.SiLU(),
        Nedensel3B(16, 4, 3, 1, 2, nedensel)).double()
