# ============================================================ 8. ara değerleme
baslik("8. Gizil gürültüde ara değerleme (S = 50, eta = 0)")


def slerp(a, b, lam):
    om = torch.acos((a.flatten() @ b.flatten()) / (a.norm() * b.norm()))
    return (torch.sin((1 - lam) * om) * a + torch.sin(lam * om) * b) / torch.sin(om)


lams = [i / 8 for i in range(9)]
g = torch.Generator(device=cihaz).manual_seed(77)
cift = [torch.randn(2, 1, 28, 28, device=cihaz, generator=g) for _ in range(8)]
lin_n, sl_n, lin_g, sl_g = [], [], [], []
ara = {}
for j, (a, b) in enumerate(cift):
    zl = torch.stack([(1 - l) * a + l * b for l in lams])
    zs = torch.stack([slerp(a, b, l) for l in lams])
    xl = ornekle(model, zl, 50, 0.0)
    xs_ = ornekle(model, zs, 50, 0.0)
    lin_n.append(float(zl[4].norm())); sl_n.append(float(zs[4].norm()))
    pl = torch.softmax(sinif((xl[4:5].clamp(-1, 1) + 1) / 2), 1).max().item()
    ps = torch.softmax(sinif((xs_[4:5].clamp(-1, 1) + 1) / 2), 1).max().item()
    lin_g.append(pl); sl_g.append(ps)
    ara[j] = (xl, xs_)
print(f"|x_T|: uçlar ort. {np.mean([float(a.norm()) for a, b in cift]):.2f} (beklenen sqrt(784) = 28); λ=0,5'te doğrusal {np.mean(lin_n):.2f}, küresel {np.mean(sl_n):.2f}")
print(f"λ = 0,5 örneğinde sınıflandırıcının en büyük olasılığı (8 çift ort.): doğrusal {np.mean(lin_g):.3f}, küresel {np.mean(sl_g):.3f}")
print(f"λ = 0,5 örneklerinin piksel std'si (8 çift ort.): doğrusal {np.mean([float(ara[j][0][4].std()) for j in ara]):.3f}, "
      f"küresel {np.mean([float(ara[j][1][4].std()) for j in ara]):.3f}; uç örnekler {np.mean([float(ara[j][1][0].std()) for j in ara]):.3f}")
