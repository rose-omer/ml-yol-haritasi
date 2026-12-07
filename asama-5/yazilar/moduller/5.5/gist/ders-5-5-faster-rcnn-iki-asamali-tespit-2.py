def kodla(gercek, capa, w=(1.0, 1.0, 1.0, 1.0)):
    """Faster R-CNN denklem (2): t = ((x-xa)/wa, (y-ya)/ha, ln(w/wa), ln(h/ha)), ağırlıklı."""
    wa = capa[:, 2] - capa[:, 0]; ha = capa[:, 3] - capa[:, 1]
    xa = capa[:, 0] + 0.5 * wa;   ya = capa[:, 1] + 0.5 * ha
    wg = gercek[:, 2] - gercek[:, 0]; hg = gercek[:, 3] - gercek[:, 1]
    xg = gercek[:, 0] + 0.5 * wg;     yg = gercek[:, 1] + 0.5 * hg
    return torch.stack([w[0] * (xg - xa) / wa, w[1] * (yg - ya) / ha,
                        w[2] * torch.log(wg / wa), w[3] * torch.log(hg / ha)], dim=1)

KIRPMA = math.log(1000.0 / 16)                            # exp taşmasını önleyen üst sınır

def coz(t, capa, w=(1.0, 1.0, 1.0, 1.0)):
    """kodla'nın tersi. t: (K, 4*S) (sınıf başına S kutu olabilir); çıkış (K, 4*S)."""
    wa = capa[:, 2] - capa[:, 0]; ha = capa[:, 3] - capa[:, 1]
    xa = capa[:, 0] + 0.5 * wa;   ya = capa[:, 1] + 0.5 * ha
    dx = t[:, 0::4] / w[0]; dy = t[:, 1::4] / w[1]
    dw = (t[:, 2::4] / w[2]).clamp(max=KIRPMA); dh = (t[:, 3::4] / w[3]).clamp(max=KIRPMA)
    x = dx * wa[:, None] + xa[:, None]; y = dy * ha[:, None] + ya[:, None]
    ww = torch.exp(dw) * wa[:, None];   hh = torch.exp(dh) * ha[:, None]
    return torch.stack([x - 0.5 * ww, y - 0.5 * hh, x + 0.5 * ww, y + 0.5 * hh], dim=2).flatten(1)
