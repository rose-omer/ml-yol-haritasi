def giou_cift(a, b):
    """a (N,4), b (M,4) xyxy -> (iou, giou) (N,M). Sıfırdan."""
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    kes = wh[..., 0] * wh[..., 1]
    birlesim = aa[:, None] + ab[None, :] - kes
    iou = kes / birlesim
    lt2 = torch.min(a[:, None, :2], b[None, :, :2])
    rb2 = torch.max(a[:, None, 2:], b[None, :, 2:])
    wh2 = (rb2 - lt2).clamp(min=0)
    kapsa = wh2[..., 0] * wh2[..., 1]
    return iou, iou - (kapsa - birlesim) / kapsa
