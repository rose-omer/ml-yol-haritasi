def bilineer(x, px, py):
    """x (H, W); (px = sütun, py = satır) tamsayı indeksi piksel merkezidir. Sınır dışı 0."""
    H, W = x.shape
    x0, y0 = math.floor(px), math.floor(py)
    v = 0.0
    for yy in (y0, y0 + 1):
        for xx in (x0, x0 + 1):
            if 0 <= xx < W and 0 <= yy < H:
                v += max(0, 1 - abs(px - xx)) * max(0, 1 - abs(py - yy)) * x[yy, xx]
    return v
