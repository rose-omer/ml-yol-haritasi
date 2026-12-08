def roi_align_sifirdan(x, rois, cikis, olcek, ornek, hizali, parca=128):
    """x: (N, C, H, W); rois: (K, 5) = (görüntü no, x1, y1, x2, y2) görüntü koordinatında.
    ornek > 0: bölme başına ornek x ornek nokta; ornek <= 0: ceil(roi_boy / cikis) (uyarlamalı).
    hizali=True: koordinattan 0,5 çıkarılır (piksel merkezi kuralı)."""
    N, C, H, W = x.shape
    ph, pw = cikis
    ofs = 0.5 if hizali else 0.0
    b = rois[:, 0].long()
    x1 = rois[:, 1] * olcek - ofs; y1 = rois[:, 2] * olcek - ofs
    x2 = rois[:, 3] * olcek - ofs; y2 = rois[:, 4] * olcek - ofs
    rw = x2 - x1; rh = y2 - y1
    if not hizali:                                          # eski davranış: en az 1 hücre
        rw = rw.clamp(min=1.0); rh = rh.clamp(min=1.0)
    bw = rw / pw; bh = rh / ph
    if ornek > 0:
        gh = torch.full_like(b, ornek); gw = torch.full_like(b, ornek)
    else:
        gh = torch.ceil(rh / ph).long(); gw = torch.ceil(rw / pw).long()
    duz = x.permute(0, 2, 3, 1).reshape(N * H * W, C)       # satır = (görüntü, y, x)
    cik = x.new_zeros(rois.shape[0], C, ph, pw)
    ciftler = torch.unique(torch.stack([gh, gw], 1), dim=0)
    for g_h, g_w in ciftler.tolist():
        if g_h == 0 or g_w == 0:
            continue                                       # örnek nokta yok: çıkış 0
        tum = torch.where((gh == g_h) & (gw == g_w))[0]
        for bas in range(0, tum.numel(), parca):
            i = tum[bas:bas + parca]
            iy = torch.arange(g_h, device=x.device, dtype=x.dtype)
            ix = torch.arange(g_w, device=x.device, dtype=x.dtype)
            py = torch.arange(ph, device=x.device, dtype=x.dtype)
            px = torch.arange(pw, device=x.device, dtype=x.dtype)
            # y: (k, ph, gh); x: (k, pw, gw) — torchvision ile aynı ifade sırası
            Y = (y1[i, None, None] + py[None, :, None] * bh[i, None, None]
                 + (iy[None, None, :] + 0.5) * bh[i, None, None] / g_h)
            X = (x1[i, None, None] + px[None, :, None] * bw[i, None, None]
                 + (ix[None, None, :] + 0.5) * bw[i, None, None] / g_w)
            Y = Y[:, :, :, None, None].expand(-1, ph, g_h, pw, g_w)
            X = X[:, None, None, :, :].expand(-1, ph, g_h, pw, g_w)
            gecerli = ~((Y < -1.0) | (Y > H) | (X < -1.0) | (X > W))
            Yc = Y.clamp(min=0); Xc = X.clamp(min=0)
            y0 = Yc.floor().long(); x0 = Xc.floor().long()
            uy = y0 >= H - 1; ux = x0 >= W - 1
            y0 = torch.where(uy, H - 1, y0); x0 = torch.where(ux, W - 1, x0)
            Yc = torch.where(uy, y0.to(x.dtype), Yc); Xc = torch.where(ux, x0.to(x.dtype), Xc)
            y1i = torch.where(uy, y0, y0 + 1); x1i = torch.where(ux, x0, x0 + 1)
            ly = Yc - y0; lx = Xc - x0; hy = 1 - ly; hx = 1 - lx
            taban = (b[i] * H * W)[:, None, None, None, None]
            def al(yy, xx):
                return duz[(taban + yy * W + xx).reshape(-1)].view(*yy.shape, C)
            deger = ((hy * hx * gecerli)[..., None] * al(y0, x0) + (hy * lx * gecerli)[..., None] * al(y0, x1i)
                     + (ly * hx * gecerli)[..., None] * al(y1i, x0) + (ly * lx * gecerli)[..., None] * al(y1i, x1i))
            # deger: (k, ph, gh, pw, gw, C) -> bölme içi ortalama
            cik[i] = (deger.sum(dim=(2, 4)) / max(g_h * g_w, 1)).permute(0, 3, 1, 2)
    return cik
