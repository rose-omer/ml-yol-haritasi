def banka_al(idx, oran, tohum_=0, ozn=ZE):
    """İndekslerden tam banka; oran<1 ise açgözlü çekirdek küme. Dönüş (M, seçim süresi s, tam banka satırı)."""
    M = ozn[torch.as_tensor(idx, device=cihaz)].reshape(-1, D)
    n_tam = len(M)
    if oran >= 1.0:
        return M, 0.0, n_tam
    t = zaman()
    sec = acgozlu_cekirdek(M, int(n_tam * oran), 128, seed=tohum_)
    Mc = M[sec]
    return Mc, zaman() - t, n_tam

def skorla(M, Q=QT):
    """Q (83,hw,D) -> görüntü skoru (83,), harita (83,256,256), yama skoru (83,hw), ms/görüntü."""
    t0 = zaman()
    s_y, ix = en_yakin_komsu(Q.reshape(-1, D), M)
    s_y = s_y.reshape(len(Q), -1); ix = ix.reshape(len(Q), -1)
    sg = goruntu_skoru(Q, s_y, ix, M, b=9, yeniden=True)
    ms = (zaman() - t0) / len(Q) * 1000
    return sg, harita_olustur(s_y, H0, W0, BOY), s_y, ms

def olc(sg, H, Vx=V, Tx=T):
    """Eşikler doğrulamada seçilir; test bölümünde tek ölçüm. Dönüş sözlüğü."""
    s = sg.detach().cpu().numpy() if torch.is_tensor(sg) else sg
    ei, _ = esik_f1(s[Vx], y[Vx])
    f1i, tp, fp, fn = f1_skor(y[Tx], (s[Tx] >= ei).astype(int))
    auc_i = float(roc_auc_score(y[Tx], s[Tx]))
    vt = torch.from_numpy(Vx).to(cihaz); tt_ = torch.from_numpy(Tx).to(cihaz)
    ep, _ = piksel_esik(H[vt], MK[vt])
    Ht, Mt = H[tt_], MK[tt_]
    tp_ = int(((Ht >= ep) & Mt).sum()); fp_ = int(((Ht >= ep) & ~Mt).sum()); fn_ = int(((Ht < ep) & Mt).sum())
    f1p = 2 * tp_ / max(2 * tp_ + fp_ + fn_, 1)
    _, f1p_orak = piksel_esik(Ht, Mt)
    return dict(auc_i=auc_i, f1_i=f1i, ya=fp, ka=fn, auc_p=auroc_gpu(Ht, Mt), f1_p=f1p, f1_p_orak=f1p_orak, esik_i=ei, esik_p=ep)
