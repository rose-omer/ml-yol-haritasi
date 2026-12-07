def c_yuvarla(v):
    """C round(): yarımı sıfırdan uzağa yuvarlar (torch.round yarımı çifte yuvarlar)."""
    return math.floor(v + 0.5) if v >= 0 else -math.floor(-v + 0.5)

def roi_pool_sifirdan(x, rois, cikis, olcek):
    """Fast R-CNN RoI Pooling (torchvision kuralı): köşe ve bölme sınırları tam sayıya nicemlenir."""
    N, C, H, W = x.shape
    ph, pw = cikis
    cik = x.new_zeros(rois.shape[0], C, ph, pw)
    for k, (b, xa, ya, xb, yb) in enumerate(rois.tolist()):
        xs, ys = c_yuvarla(xa * olcek), c_yuvarla(ya * olcek)
        xe, ye = c_yuvarla(xb * olcek), c_yuvarla(yb * olcek)
        rw = max(xe - xs + 1, 1); rh = max(ye - ys + 1, 1)
        bh = rh / ph; bw = rw / pw
        for i in range(ph):
            h0 = min(max(math.floor(i * bh) + ys, 0), H); h1 = min(max(math.ceil((i + 1) * bh) + ys, 0), H)
            for j in range(pw):
                w0 = min(max(math.floor(j * bw) + xs, 0), W); w1 = min(max(math.ceil((j + 1) * bw) + xs, 0), W)
                if h1 > h0 and w1 > w0:
                    cik[k, :, i, j] = x[int(b), :, h0:h1, w0:w1].amax(dim=(1, 2))
    return cik
