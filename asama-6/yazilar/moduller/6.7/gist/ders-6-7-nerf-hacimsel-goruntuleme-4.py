def hiyerarsik(ag, o, d, Nc, Nf, g, rastgele=True):
    """Kaba ağ -> ağırlık (5) -> ters CDF -> birleşik sıralı örnekler -> ince ağ."""
    ag_k, ag_i = ag
    ts_c = katmanli(len(o), Nc, g, rastgele)
    Cc, w, _, _ = isin_yap(ag_k, o, d, ts_c)
    with torch.no_grad():
        ts_f = ters_cdf(ts_c, w.detach(), Nf, g, rastgele)
        ts = torch.sort(torch.cat([ts_c, ts_f], -1), -1).values
    Cf, wf, D, A = isin_yap(ag_i, o, d, ts)
    return Cc, Cf, wf, D, A, ts
