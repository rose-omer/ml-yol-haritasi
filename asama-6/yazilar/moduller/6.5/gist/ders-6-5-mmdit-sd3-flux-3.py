def yazi_ver(y):
    """Oyuncak yazı: [rakam, çift/tek, küçük/büyük] = [y, 10 + y%2, 12 + (y >= 5)]."""
    return torch.stack([y, 10 + y % 2, 12 + (y >= 5).long()], dim=1)


def parametre(m):
    return sum(q.numel() for q in m.parameters())


def blok_parametre(d, dh):
    """İki akışlı bloğun parametre sayısı (QK-norm dahil): akış başına 18 d^2 + 15 d + 2 dh."""
    return 2 * (18 * d * d + 15 * d + 2 * dh)


def mac_blok(T, L, d, ortak=True):
    """Bir bloğun örnek başına çarpma-toplama sayısı. Doğrusal: her token için qkv + çıkış + MLP = 12 d^2; modülasyon 2 x 6 d^2;
    dikkat: QK^T ve AV = 2 (L+T)^2 d."""
    n = T + L
    return 12 * n * d * d + (12 * d * d if ortak else 6 * d * d) + 2 * n * n * d
