def gauss_ciz(mu_w, sigma_w, renk, opak, K, R, t, H, W, parca=3072):
    """Piksel hizalı izotropik Gauss'lar (Σ = σ² I, dünya birimi) -> hedef kameraya izdüşüm (Ders 0028: Σ' = J W Σ W^T J^T)
    -> alfa (Ders 0029 alfa_hesapla) -> z'ye göre sırala -> önden arkaya birleştir (birlestir)."""
    mu = mu_w.reshape(-1, 3).to(DEV, torch.float32)
    sg = sigma_w.reshape(-1).to(DEV, torch.float32)
    Rg, tg = R.to(DEV, torch.float32), t.to(DEV, torch.float32)
    fx, fy, cx, cy = [float(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])]
    Xk = mu @ Rg.T + tg
    x, y, z = Xk[:, 0], Xk[:, 1], Xk[:, 2]
    ok = z > 0.2
    s2 = sg ** 2
    S11 = s2 * (fx ** 2 / z ** 2 + fx ** 2 * x ** 2 / z ** 4) + EPS_GENISLET
    S12 = s2 * (fx * fy * x * y / z ** 4)
    S22 = s2 * (fy ** 2 / z ** 2 + fy ** 2 * y ** 2 / z ** 4) + EPS_GENISLET
    det = S11 * S22 - S12 ** 2
    Kd = dict(mu=torch.stack([fx * x / z + cx, fy * y / z + cy], 1), A=S22 / det, B=-S12 / det, C=S11 / det,
              opak=opak.reshape(-1).to(DEV, torch.float32), renk=renk.reshape(-1, 3).to(DEV, torch.float32))
    Kd = {k: v[ok] for k, v in Kd.items()}
    Kd = sirala(Kd, z[ok])
    pix = piksel_ayri(H, W)[..., :2].reshape(-1, 2).to(DEV, torch.float32)
    cikis = []
    with torch.no_grad():
        for i in range(0, pix.shape[0], parca):
            C, _, _, _ = birlestir(alfa_hesapla(Kd, pix[i:i + parca]), Kd["renk"])
            cikis.append(C)
    return torch.cat(cikis).reshape(H, W, 3).to("cpu", D64).clamp(0, 1)
