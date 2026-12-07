def bern_h(c):
    c = np.clip(c, 1e-12, 1 - 1e-12)
    return -(c * np.log(c) + (1 - c) * np.log(1 - c))


ESIK_ADAY = 0.1
hata_im, skorlar = [], {"max(1-c)": [], "ort(1-c)": [], "toplam H(c)": [], "gri bölge sayısı": [], "kutu sayısı": []}
for ad in adlar:
    tp, fp, fn, _ = esle(ad, 0.5)
    hata_im.append(1 - 2 * tp / max(2 * tp + fp + fn, 1))
    s = tahm[ad][0]; s = s[s >= ESIK_ADAY]
    u = 1 - s
    skorlar["max(1-c)"].append(u.max() if len(u) else 1.0)
    skorlar["ort(1-c)"].append(u.mean() if len(u) else 1.0)
    skorlar["toplam H(c)"].append(bern_h(s).sum())
    skorlar["gri bölge sayısı"].append(int(((s > 0.1) & (s < 0.5)).sum()))
    skorlar["kutu sayısı"].append(int((s >= 0.5).sum()))
