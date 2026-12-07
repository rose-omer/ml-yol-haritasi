def esle(ad, esik, iou_esik=0.5):
    """Açgözlü eşleme (skora göre). Dönüş: TP, FP, FN, eşleşen çiftlerin IoU'ları."""
    s, c, xy = tahm[ad]; k = s >= esik
    s, c, xy = s[k], c[k], xy[k]
    gc, gxy, _ = gt[ad]
    sira = np.argsort(-s)
    kullan = np.zeros(len(gc), bool); ious = []
    tp = 0
    if len(gc) and len(s):
        I = iou_xyxy(xy, gxy)
        for i in sira:
            j = [(I[i, j], j) for j in range(len(gc)) if not kullan[j] and gc[j] == c[i] and I[i, j] >= iou_esik]
            if j:
                v, jj = max(j); kullan[jj] = True; tp += 1; ious.append(v)
    return tp, len(s) - tp, len(gc) - tp, ious
