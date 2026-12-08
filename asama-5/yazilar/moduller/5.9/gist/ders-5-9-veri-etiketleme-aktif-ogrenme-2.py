def iou_xyxy(a, b):
    """a: (N,4), b: (M,4) xyxy -> (N,M)."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + ab[None, :] - i)


def iou_kayma(w, h, sx, sy):
    kx, ky = max(w - abs(sx), 0), max(h - abs(sy), 0)
    return kx * ky / (2 * w * h - kx * ky)

def jitter(b, sig, rng):
    """Her kenar, kutunun kendi genişlik/yükseklik oranının sig katı Gauss gürültüyle kayar."""
    w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
    d = rng.normal(0, sig, b.shape) * np.stack([w, h, w, h], 1)
    r = b + d
    r[:, 2] = np.maximum(r[:, 2], r[:, 0] + 1); r[:, 3] = np.maximum(r[:, 3], r[:, 1] + 1)
    return r
