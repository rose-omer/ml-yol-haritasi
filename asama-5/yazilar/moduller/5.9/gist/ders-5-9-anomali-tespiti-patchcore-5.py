def degerlendir(M, Q_, h, w, boy=224, yeniden=True, b=9, maske=pozitif_piksel, pro=False):
    """M banka; Q_ (83,hw,D). Dönüş sözlüğü."""
    t0 = zaman()
    s_y, ix = en_yakin_komsu(Q_.reshape(-1, Q_.shape[-1]), M)
    s_y = s_y.reshape(Q_.shape[0], -1); ix = ix.reshape(Q_.shape[0], -1)
    sg = goruntu_skoru(Q_, s_y, ix, M, b=b, yeniden=yeniden)
    sure = (zaman() - t0) / Q_.shape[0] * 1000
    hr = harita_olustur(s_y, h, w, boy)
    r = dict(img=roc_auc_score(y, sg.cpu().numpy()), pix=auroc_gpu(hr, maske), sure=sure, skor=sg.cpu().numpy(), harita=hr, s_yama=s_y)
    if pro:
        r["pro"], r["nbolge"] = pro_skoru(hr, maske)
    return r
