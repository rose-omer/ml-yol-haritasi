def kesit_w1(a, b):
    """Kesilmiş Wasserstein-1: 128 yönde izdüşüm, sıralı örneklerin ortalama mutlak farkı."""
    return float((torch.sort(a @ yon.T, 0).values - torch.sort(b @ yon.T, 0).values).abs().mean())


@torch.no_grad()
def euler(m, x, n):
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def rk4_model(m, x, t1, n):
    return rk4(lambda t, z: m(z, t), x, 0.0, t1, n)


print(f"gürültü tabanı: iki bağımsız veri örneği arasında SW1 = {kesit_w1(ref, ref2):.4f}; "
      f"verinin aylara uzaklığı ortalaması = {d5.aylara_uzaklik(ref).mean():.4f}")
print(f"{'yöntem':>10}{'NFE':>6}{'SW1':>9}{'aylara uzaklık':>16}")
sonuc9 = {}
for n in (1, 2, 4, 8, 20, 100):
    xg = euler(model, x0s, n)
    sonuc9[n] = xg
    print(f"{'Euler':>10}{n:6d}{kesit_w1(xg, ref):9.4f}{d5.aylara_uzaklik(xg).mean():16.4f}")
