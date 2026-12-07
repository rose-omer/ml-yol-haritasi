def yogunlastir(P, z, gtop, gvek, gsay, tau_pos, tau_s, nmax, eps_a, smax_ust, g):
    """Klon / bölme / budama. Dönüş: yeni (P, z), sayaçlar."""
    with torch.no_grad():
        N = P["mu"].shape[0]
        gort = gtop / gsay.clamp(min=1)
        smax = torch.exp(P["log_s"]).max(1).values
        aday = gort > tau_pos
        if N + int(aday.sum()) > nmax:                                  # bütçe: en büyük gradyanlılar
            kalan = max(nmax - N, 0)
            sira_ = torch.argsort(gort * aday, descending=True)[:kalan]
            aday = torch.zeros_like(aday); aday[sira_] = True
        bol = aday & (smax > tau_s)
        klon = aday & ~bol
        n_bol, n_klon = int(bol.sum()), int(klon.sum())
        # klon: aynı Gauss, ortalama negatif gradyan yönünde 1 piksel
        yon = -gvek[klon] / gvek[klon].norm(dim=1, keepdim=True).clamp(min=1e-12)
        yeni = {k: [P[k][klon].clone()] for k in P}
        yeni["mu"][0] = P["mu"][klon] + yon
        zy = [z[klon]]
        # bölme: iki yavru, ortalama ata Gauss'tan örneklenir (Σ'nın R diag(s) çarpanı), ölçek / 1,6
        for _ in range(2):
            n01 = torch.randn(n_bol, 2, generator=g, device=P["mu"].device)
            c, sn = torch.cos(P["theta"][bol]), torch.sin(P["theta"][bol])
            sc = torch.exp(P["log_s"][bol]) * n01
            ofs = torch.stack([c * sc[:, 0] - sn * sc[:, 1], sn * sc[:, 0] + c * sc[:, 1]], 1)
            for k in P:
                v = P[k][bol].clone()
                if k == "mu":
                    v = v + ofs
                if k == "log_s":
                    v = v - math.log(1.6)
                yeni[k].append(v)
            zy.append(z[bol])
        tut = ~bol
        Pn = {k: torch.cat([P[k][tut]] + yeni[k]) for k in P}
        zn = torch.cat([z[tut]] + zy)
        # budama: saydam ya da çok büyük
        ok = (torch.sigmoid(Pn["opak"]) >= eps_a) & (torch.exp(Pn["log_s"]).max(1).values <= smax_ust)
        n_buda = int((~ok).sum())
        Pn = {k: v[ok].clone().requires_grad_(True) for k, v in Pn.items()}
        return Pn, zn[ok], n_klon, n_bol, n_buda
