def belirsizlik_noktalari(logit, K, oversample=3.0, onem=0.75):
    """logit (R,H,W). K*oversample rastgele nokta; belirsizlik = -|logit|; en belirsiz onem*K tanesi + (1-onem)*K rastgele."""
    R = logit.shape[0]
    n_ust = int(K * oversample)
    xy = torch.rand(R, n_ust, 2, device=logit.device)
    belirsiz = -nokta_ornekle(logit, xy).abs()
    k_onem = int(onem * K)
    idx = belirsiz.topk(k_onem, dim=1)[1]
    sec = torch.gather(xy, 1, idx[:, :, None].expand(-1, -1, 2))
    if K - k_onem > 0:
        sec = torch.cat([sec, torch.rand(R, K - k_onem, 2, device=logit.device)], 1)
    return sec
