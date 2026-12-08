def seviye_ata(kutular, k0=4, kanonik=224, kmin=2, kmax=5):
    """FPN denklem (1): k = floor(k0 + log2(sqrt(wh)/224)), [kmin, kmax]'a kırpılır."""
    s = torch.sqrt((kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]))
    k = torch.floor(k0 + torch.log2(s / kanonik) + torch.tensor(1e-6, dtype=s.dtype))
    return k.clamp(kmin, kmax)

def coklu_roi_align(P4, oneriler, boyut):
    """MultiScaleRoIAlign: her öneriyi FPN denklem (1) ile P2..P5'ten birine ata, 7x7 RoIAlign."""
    sev = seviye_ata(oneriler)
    cik = P4[0].new_zeros(len(oneriler), P4[0].shape[1], 7, 7)
    for k in range(2, 6):
        i = torch.where(sev == k)[0]
        if len(i):
            r = torch.cat([torch.zeros(len(i), 1, device=oneriler.device), oneriler[i]], 1)
            cik[i] = roi_align_sifirdan(P4[k - 2], r, (7, 7), 1 / 2 ** k, 2, False)
    return cik, sev
