import torch, torchvision
from torchvision.transforms import v2
torch.manual_seed(0)
x = torch.rand(8, 3, 32, 32); y = torch.arange(8) % 4
for sinif in (v2.MixUp, v2.CutMix):
    xo, yo = sinif(alpha=1.0, num_classes=4)(x, y)
    print(sinif.__name__, tuple(xo.shape), tuple(yo.shape), "satır toplamı 1:", bool(torch.allclose(yo.sum(1), torch.ones(8))))
    print("  ilk iki etiket satırı:", [[round(v, 3) for v in r] for r in yo[:2].tolist()])
    try: sinif(alpha=1.0)(x, y)
    except ValueError as e: print("  num_classes yok:", e)
    try: sinif(alpha=1.0, num_classes=4)(x[0], y[0])
    except ValueError as e: print("  tek görüntü:", str(e)[:60], "...")
# MixUp: lam*x + (1-lam)*x.roll(1,0)
xo, yo = v2.MixUp(alpha=1.0, num_classes=4)(x, y)
lam = yo[0, y[0]].item()
print("MixUp fark:", float((xo - (lam * x + (1 - lam) * x.roll(1, 0))).abs().max()))
# CutMix: etiket ağırlığı = görünen alan oranı
xa = torch.arange(4).float().view(4, 1, 1, 1).expand(4, 1, 8, 8) + 1
ya = torch.arange(4)
xo, yo = v2.CutMix(alpha=1.0, num_classes=4)(xa, ya)
for i in range(2):
    print(f"  örnek {i}: kendi piksel oranı {(xo[i] == xa[i]).float().mean().item():.4f}  etiket ağırlığı {yo[i, ya[i]].item():.4f}")
# RandomErasing
re = v2.RandomErasing(p=1.0); img = torch.ones(3, 100, 100)
al = []
for _ in range(2000):
    al.append((re(img)[0] == 0).float().mean().item())
al = torch.tensor(al); print("RandomErasing alan min/ort/maks:", round(al.min().item(), 4), round(al.mean().item(), 3), round(al.max().item(), 4))
# RandAugment
ra = v2.RandAugment(); u = (torch.rand(3, 32, 32) * 255).to(torch.uint8)
o = ra(u); print("RandAugment", tuple(o.shape), o.dtype, ra.num_ops, ra.magnitude, ra.num_magnitude_bins)
rr = v2.RandomResizedCrop(24); print("RandomResizedCrop", rr.scale, rr.ratio)
