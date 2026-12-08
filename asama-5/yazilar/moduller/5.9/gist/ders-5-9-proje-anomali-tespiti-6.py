def golge_yari(X, aci, kayma, gucu=0.55, yumusak=8.0):
    """Yarı düzlem gölgesi: yumuşak kenarlı (sigmoid), taraf: konum·(cos,sin) < kayma."""
    yy, xx = torch.meshgrid(torch.arange(BOY, dtype=torch.float32), torch.arange(BOY, dtype=torch.float32), indexing="ij")
    c = (xx - BOY / 2) * math.cos(aci) + (yy - BOY / 2) * math.sin(aci)
    m = torch.sigmoid((kayma - c) / yumusak)
    return (X * (1 - m * (1 - gucu))).clamp(0, 1)

def artirim(X, s):
    """Eğitim artırımı: x0.7, x1.3 ve rastgele yarı düzlem gölgesi (açı rastgele, kayma -60..60, güç 0.55). Testteki yarı düzlem gölgeleri aynı aile; parametreleri çekilenlerden biri değil."""
    g = np.random.RandomState(500 + s)
    gol = torch.stack([golge_yari(X[i:i + 1], float(g.uniform(0, 2 * math.pi)), float(g.uniform(-60, 60)))[0] for i in range(len(X))])
    return torch.cat([X, parlaklik(X, 0.7), parlaklik(X, 1.3), gol])
