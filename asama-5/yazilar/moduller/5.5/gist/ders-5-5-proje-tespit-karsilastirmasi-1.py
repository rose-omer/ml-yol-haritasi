        eslesen = np.zeros(len(G), bool)
        iou = box_iou(torch.tensor(b), G).numpy() if len(b) else np.zeros((0, len(G)))
        for j in np.argsort(-s):
            ayni = np.where((gc == c[j]) & ~eslesen & (iou[j] >= 0.5))[0]
            if len(ayni):
                g = ayni[iou[j][ayni].argmax()]; eslesen[g] = True; tp += 1
            elif len(G) and ((gc == c[j]) & (iou[j] >= 0.5)).any():
                fp_yin += 1
            elif len(G) and ((gc != c[j]) & (iou[j] >= 0.5)).any():
                fp_sinif += 1
            elif len(G) and ((gc == c[j]) & (iou[j] >= 0.1)).any():
                fp_konum += 1
            else:
                fp_arka += 1
        for g in range(len(G)):
            a = (G[g, 2] - G[g, 0]).item() * (G[g, 3] - G[g, 1]).item()
            boy = "small" if a < 32 ** 2 else ("medium" if a < 96 ** 2 else "large")
            gtn[boy] += 1
            if not eslesen[g]:
