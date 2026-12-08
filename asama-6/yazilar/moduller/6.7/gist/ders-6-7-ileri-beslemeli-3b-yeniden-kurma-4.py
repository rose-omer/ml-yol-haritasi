def tek_gauss_goruntu(u0, alfa):
    return alfa * torch.exp(-0.5 * ((XG - u0) / SIG) ** 2)


def u_of(b):
    return FOK * BAZ / b                                       # 1B yeni görünümde kayma (piksel)


zdog = 9
u_hedef = u_of(bmerkez[zdog])
hedef = tek_gauss_goruntu(u_hedef, 1.0)
print(f"oyuncak: 1B yeni görünüm, kaymalar u(b) = f B / b; doğru kova z* = {zdog} (b = {bmerkez[zdog]:.4f}), kayma {u_hedef:.3f} piksel; Gauss std = {SIG} piksel")
print("  komşu kova kaymaları (piksel): " + ", ".join(f"{u_of(bmerkez[j]):.2f}" for j in range(ZK)))


def egit_olasilik(tohum, adim=600, lr=0.1):
    g = torch.Generator().manual_seed(tohum)
    lg = torch.zeros(ZK, dtype=D64, requires_grad=True)
    opt = torch.optim.Adam([lg], lr=lr)
    kayit = {}
    for a in range(adim + 1):
        phi = torch.softmax(lg, 0)
        if a in (0, 50, 100, 200, 400, 600):
            kayit[a] = (phi.detach().clone(), (phi.detach() ** 2).sum().item())
        z = torch.multinomial(phi.detach(), 1, generator=g).item()      # örnekleme türevlenemez
        alfa = phi[z]                                                    # (alfa = phi_z) tek yol: gradyan phi'ye akar
        img = tek_gauss_goruntu(u_of(bmerkez[z]).detach(), alfa)
        kay = ((img - hedef) ** 2).sum()
        opt.zero_grad()
        kay.backward()
        opt.step()
    return kayit
