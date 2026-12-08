def girdiler(batch, tohum=0):
    g = torch.Generator().manual_seed(tohum)
    dist = (torch.rand(batch, N, 4, generator=g) * 6.0 + 0.1).cuda()
    cls = (torch.randn(batch, N, NC, generator=g) * 2.5).cuda()
    return dist, cls


def karsilastir(m, dist, cls, tab):
    m.hazirla(dist, cls)
    with torch.cuda.stream(m.akis):
        m.kos()
    m.akis.synchronize()
    k, s, c = ref_coz(dist, cls, tab)
    return (float((m.kutu - k).abs().max()), float((m.skor - s).abs().max()), int((m.kimlik != c).sum()))
