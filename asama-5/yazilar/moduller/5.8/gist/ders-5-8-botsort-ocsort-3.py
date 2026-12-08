def kutu_warp(k, A):
    """Denklem (6)-(7) ile: merkez afin, (w, h) M ile."""
    k = np.asarray(k, float).reshape(-1, 4)
    w, h = k[:, 2] - k[:, 0], k[:, 3] - k[:, 1]
    M = A[:, :2]
    c = np.c_[k[:, 0] + w / 2, k[:, 1] + h / 2] @ M.T + A[:, 2]
    wh = np.c_[w, h] @ M.T
    return np.c_[c[:, 0] - wh[:, 0] / 2, c[:, 1] - wh[:, 1] / 2, c[:, 0] + wh[:, 0] / 2, c[:, 1] + wh[:, 1] / 2]

def gt_ardisik_iou(s, kamera):
    """Ardışık iki karedeki aynı GT yayasının IoU ortalaması: önceki kutu telafisiz ve telafili."""
    a, b, n = [], [], 0
    for t in range(1, len(GT[s])):
        id0, k0, c0, f0 = GT[s][t - 1]; id1, k1, c1, f1 = GT[s][t]
        m0 = (c0 == 1) & (f0 != 0); m1 = (c1 == 1) & (f1 != 0)
        ortak, i0, i1 = np.intersect1d(id0[m0], id1[m1], return_indices=True)
        if len(ortak) == 0:
            continue
        K0 = k0[m0][i0]; K1 = k1[m1][i1]
        w = kutu_warp(K0, kamera[t])
        for p in range(len(ortak)):
            a.append(iou_matris(K0[p:p + 1], K1[p:p + 1])[0, 0]); b.append(iou_matris(w[p:p + 1], K1[p:p + 1])[0, 0])
    return np.mean(a), np.mean(b), len(a)
