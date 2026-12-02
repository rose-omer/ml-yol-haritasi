import torch
import torch.nn as nn
from torchvision.ops import StochasticDepth

class OnAktivasyonBlok(nn.Module):
    """Pre-activation temel blok: y = x + F(x), F = conv(relu(bn(conv(relu(bn(x))))))."""
    def __init__(self, c_giris, c_cikis, adim=1, sd_orani=0.0):   # sd_orani: dalın ATILMA olasılığı
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_giris)
        self.conv1 = nn.Conv2d(c_giris, c_cikis, 3, adim, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_cikis)
        self.conv2 = nn.Conv2d(c_cikis, c_cikis, 3, 1, 1, bias=False)
        # boyut ya da çözünürlük değişiyorsa izdüşüm kısayolu (1x1 evrişim)
        self.kisayol = None
        if adim != 1 or c_giris != c_cikis:
            self.kisayol = nn.Conv2d(c_giris, c_cikis, 1, adim, bias=False)
        self.sd = StochasticDepth(sd_orani, mode="row")   # dalı örnek başına kapatır; ters ölçekli
        nn.init.zeros_(self.conv2.weight)   # sıfır ilklendirme: dalın SON katmanı sıfır; dal başlangıçta 0 verir

    def forward(self, x):
        z = torch.relu(self.bn1(x))
        kisa = x if self.kisayol is None else self.kisayol(z)   # pre-act'te izdüşüm ReLU(BN(x)) üzerinden alınır
        dal = self.conv2(torch.relu(self.bn2(self.conv1(z))))
        return kisa + self.sd(dal)
