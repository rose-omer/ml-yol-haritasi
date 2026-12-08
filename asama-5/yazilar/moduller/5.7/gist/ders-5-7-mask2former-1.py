def maskeli_dikkat(Q, K, V, ileri, olcek=None, duzelt=True):
    """Eş. (2)-(3). Q (N,C); K, V (L,C); ileri (N,L) bool: True = anahtar sorguya görünür (ön plan).
    Dönen: (çıktı (N,C), dikkat ağırlıkları (N,L)). Artık yol (+X) çağıranda eklenir.
    duzelt: tamamı maskeli satır (ön plan boş) için maske kaldırılır (resmî uygulama)."""
    C = Q.shape[-1]
    olcek = C ** -0.5 if olcek is None else olcek
    if duzelt:
        ileri = ileri | (~ileri.any(-1, keepdim=True))
    M = torch.where(ileri, 0.0, float("-inf")).to(Q.dtype)
    w = torch.softmax(M + olcek * Q @ K.T, dim=-1)
    return w @ V, w

def dikkat_maskesi(mask_logit, boy):
    """Önceki katmanın maske logitinden (N,h,w) bir sonraki katmanın anahtar çözünürlüğü için (N,Hl*Wl) ön plan maskesi:
    boyuta çift doğrusal yeniden örnekle, sigmoid, 0,5 ile eşikle."""
    m = F.interpolate(mask_logit[None].float(), size=boy, mode="bilinear", align_corners=False)[0]
    return (m.sigmoid().flatten(1) >= 0.5)
