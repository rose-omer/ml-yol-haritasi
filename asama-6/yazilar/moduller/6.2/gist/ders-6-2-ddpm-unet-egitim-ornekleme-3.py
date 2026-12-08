# ---------------------------------------------------------------- değerlendirme (Ders 0001)
class Siniflandirici(nn.Module):
    """Ders 0001'deki MNIST sınıflandırıcısının aynısı; oznitelik() 128 boyut, girdi [0, 1]."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def oznitelik(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return F.relu(self.f1(x.flatten(1)))

    def forward(self, x):
        return self.f2(self.oznitelik(x))


def fid_hesapla(mu1, S1, mu2, S2):
    """Ders 0001'deki FID: ||mu1 - mu2||^2 + tr(S1 + S2 - 2 (S1 S2)^(1/2)); gerçek kısım alınır."""
    from scipy.linalg import sqrtm
    kok = sqrtm(S1 @ S2)
    kok = np.real(kok)
    fark = mu1 - mu2
    return float(fark @ fark + np.trace(S1) + np.trace(S2) - 2.0 * np.trace(kok))


@torch.no_grad()
def degerlendir(sinif, x, mu_ref, S_ref):
    """x: [-1, 1] ölçekli örnekler. Döndürür: (FID, sınıf sayımları, ortalama en büyük olasılık)."""
    x01 = ((x.clamp(-1, 1) + 1) / 2).float()
    oz, olas = [], []
    for i in range(0, len(x01), 2000):
        p = x01[i:i + 2000]
        oz.append(sinif.oznitelik(p).double().cpu())
        olas.append(F.softmax(sinif(p), dim=1).double().cpu())
    oz = torch.cat(oz).numpy()
    olas = torch.cat(olas)
    fid = fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    sayim = torch.bincount(olas.argmax(1), minlength=10).tolist()
    return fid, sayim, olas.max(1).values.mean().item()


def izgara(x, satir):
    """n x 1 x 28 x 28 ([-1, 1]) -> (satir*28) x (n/satir*28) numpy, [0, 1]."""
    x = ((x.clamp(-1, 1) + 1) / 2).squeeze(1).cpu().numpy()
    n = len(x)
    sut = n // satir
    return x[:satir * sut].reshape(satir, sut, 28, 28).transpose(0, 2, 1, 3).reshape(satir * 28, sut * 28)
