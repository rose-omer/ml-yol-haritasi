def kalinti(uf):
    ts, xs = torch.meshgrid(torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9], dtype=D),
                            torch.tensor([-1.2, -0.4, 0.25, 0.9, 1.5], dtype=D), indexing="ij")
    ts, xs = ts.reshape(-1).requires_grad_(True), xs.reshape(-1).requires_grad_(True)
    p = p_marj(ts, xs)
    dp_dt = torch.autograd.grad(p.sum(), ts, retain_graph=True)[0]
    akis = p * uf(ts, xs)
    dj_dx = torch.autograd.grad(akis.sum(), xs)[0]
    return (dp_dt + dj_dx).detach(), dp_dt.detach(), ts.detach(), xs.detach()


k, dpdt, ts, xs = kalinti(u_marj)
print(f"marjinal hız (sonsal ağırlıklı): en büyük |kalıntı| = {k.abs().max():.2e}   en büyük |dp/dt| = {dpdt.abs().max():.4f}")
for i in (7, 12, 17):
    print(f"  t = {ts[i]:.1f}  x = {xs[i]:+.2f}  dp/dt = {dpdt[i]:+.6f}  d(pu)/dx = {k[i] - dpdt[i]:+.6f}  toplam = {k[i]:+.1e}")
