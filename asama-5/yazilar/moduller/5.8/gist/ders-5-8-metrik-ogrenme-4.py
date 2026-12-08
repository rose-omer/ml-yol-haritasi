def proxy_nca(e, y, P, s):
    """Proxy-NCA: L = -log( exp(-s d2(x,p_y)) / sum_{p != p_y} exp(-s d2(x,p)) ). Gömme ve vekil L2 normallidir."""
    p = F.normalize(P, dim=1)
    d2 = (2.0 - 2.0 * e @ p.T).clamp_min(0.0)
    bir_sicak = F.one_hot(y, P.shape[0]).bool()
    pay = -s * d2.gather(1, y[:, None]).squeeze(1)
    payda = torch.logsumexp((-s * d2).masked_fill(bir_sicak, float("-inf")), dim=1)
    return (payda - pay).mean()
