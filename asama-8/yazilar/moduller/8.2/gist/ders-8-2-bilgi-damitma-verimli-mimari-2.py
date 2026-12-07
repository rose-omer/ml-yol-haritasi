with torch.autocast("cuda", torch.bfloat16):
    z = m(normalle(xte[i:i + bs]))
dogru += (z.argmax(1) == yte[i:i + bs]).sum().item()
rn dogru / len(xte)


o_grad()
t_topla(m, xte, bs=1000):
al()
= []
i in range(0, len(xte), bs):
with torch.autocast("cuda", torch.bfloat16):
    out.append(m(normalle(xte[i:i + bs])).float())
rn torch.cat(out)


(ogrenci, xtr, ytr, xte, yte, epoch, tohum, ogretmen=None, T=4.0, alfa=0.1,
 beta=0.0, izdusum=None, bs=256, lr=0.1, etiket=""):
GD (Nesterov, momentum 0,9, wd 5e-4) + OneCycle. ogretmen verilirse damıtma kaybı;
 > 0 ise layer3 öznitelik damıtma (izdüşüm 1x1 evrişim + BN)."""
torch.Generator(device=CIHAZ).manual_seed(tohum)
ms = list(ogrenci.parameters()) + (list(izdusum.parameters()) if izdusum else [])
= torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
_say = epoch * (len(xtr) // bs)
= torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=adim_say, pct_start=0.15)
 time.perf_counter()
ep in range(epoch):
ogrenci.train()
if izdusum:
    izdusum.train()
sira = torch.randperm(len(xtr), device=CIHAZ, generator=g)
for i in range(len(xtr) // bs):
    idx = sira[i * bs:(i + 1) * bs]
    x, y = artir(xtr[idx], g), ytr[idx]
    with torch.autocast("cuda", torch.bfloat16):
        if ogretmen is None:
            z_s = ogrenci(x)
            kayip = F.cross_entropy(z_s.float(), y)
        else:
            with torch.no_grad():
                f_t, z_t = ileri_ozellikli(ogretmen, x) if beta > 0 else (None, ogretmen(x))
            if beta > 0:
                f_s, z_s = ileri_ozellikli(ogrenci, x)
            else:
                z_s = ogrenci(x)
            kayip, _, _ = damitma_kaybi(z_s.float(), z_t.float(), y, T, alfa)
            if beta > 0:
                kayip = kayip + beta * F.mse_loss(izdusum(f_s).float(), f_t.float())
