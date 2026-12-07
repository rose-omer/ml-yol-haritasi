def ssim(a, b):
    """Tek görüntü (H, W, 3), [0, 1]; 11×11 Gauss (σ = 1,5), geçerli evrişim, c1 = 0,01², c2 = 0,03²."""
    k = torch.arange(11, dtype=torch.float32, device=a.device) - 5
    g = torch.exp(-k ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    W = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    cv = lambda z: F.conv2d(z, W, groups=3)
    mx, my = cv(x), cv(y)
    sxx, syy, sxy = cv(x * x) - mx ** 2, cv(y * y) - my ** 2, cv(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean().item()
