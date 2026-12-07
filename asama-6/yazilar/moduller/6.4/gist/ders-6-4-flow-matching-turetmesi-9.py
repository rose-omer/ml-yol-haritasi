for d in (2, 64, 256):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(d + 1, 256), nn.Tanh(), nn.Linear(256, d))
    net.requires_grad_(False)

    def mm(x, t):
        return net(torch.cat([x, torch.full((x.shape[0], 1), float(t))], 1))

    xb = torch.randn(128, d)
    u_div(mm, xb, 0.5)                      # ısınma (ilk çağrı yavaş)
    t_a = time.perf_counter()
    _, dv_tam = u_div(mm, xb, 0.5)
    t_b = time.perf_counter()
    zb = torch.randint(0, 2, xb.shape).float() * 2 - 1
    _, dv_h = u_div(mm, xb, 0.5, zb)
    t_c = time.perf_counter()
    hata = []
    for _ in range(50):
        zz2 = torch.randint(0, 2, xb.shape).float() * 2 - 1
        hata.append(u_div(mm, xb, 0.5, zz2)[1])
    hata = torch.stack(hata)
    gos = float(hata.std(0).mean())
    print(f"{d:5d}{d:20d}{1:24d}{(t_b - t_a) * 1000:12.1f}{(t_c - t_b) * 1000:12.1f}{dv_tam.abs().mean():11.3f}{gos:14.3f}")
