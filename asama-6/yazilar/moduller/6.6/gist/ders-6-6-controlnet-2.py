def kenar(x01, esik=0.25):
    """Sobel gradyan büyüklüğü > eşik. x01: (B,1,H,W) [0,1]. Çıktı {0,1} (B,1,H,W). Canny'nin (Gauss, Sobel, ince,
    histerezis) ilk iki adımı; 28x28'de ince-leştirme ve histerezis gereksiz."""
    kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x01.device) / 8
    gx = F.conv2d(x01, kx[None, None], padding=1)
    gy = F.conv2d(x01, kx.t()[None, None], padding=1)
    return (torch.sqrt(gx ** 2 + gy ** 2) > esik).float()


def kenar_f1(a, b):
    """Örnek başına F1, 1 piksel hoşgörü (3x3 genişletme); ortalama. a, b: (B,1,H,W) {0,1}."""
    da, db = F.max_pool2d(a, 3, 1, 1), F.max_pool2d(b, 3, 1, 1)
    p = (a * db).sum((1, 2, 3)) / a.sum((1, 2, 3)).clamp(min=1)
    r = (b * da).sum((1, 2, 3)) / b.sum((1, 2, 3)).clamp(min=1)
    return (2 * p * r / (p + r).clamp(min=1e-8)).mean().item()
