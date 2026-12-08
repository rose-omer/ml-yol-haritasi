def yamala(z, p):
    """(B, C, I, I) -> (B, T, p*p*C), T = (I/p)^2. Yamalar satır sırasıyla; yama içinde (satır, sütun, kanal)."""
    B, C, I, _ = z.shape
    h = I // p
    x = z.reshape(B, C, h, p, h, p).permute(0, 2, 4, 3, 5, 1)    # B h w py px C
    return x.reshape(B, h * h, p * p * C)


def yama_geri(x, p, c):
    """(B, T, p*p*c) -> (B, c, I, I): yamalamanın tersi (unpatchify)."""
    B, T, _ = x.shape
    h = int(round(T ** 0.5))
    x = x.reshape(B, h, h, p, p, c).permute(0, 5, 1, 3, 2, 4)    # B c h py w px
    return x.reshape(B, c, h * p, h * p)
