def karisiklik(y, p, K):
    """C[i, j] = gerçek sınıfı i, tahmini j olan piksel sayısı."""
    return np.bincount(y.ravel() * K + p.ravel(), minlength=K * K).reshape(K, K)


def iou_sinif(C):
    """IoU_c = TP / (TP + FP + FN) = C_cc / (satır_c + sütun_c - C_cc). Sınıf yoksa nan."""
    tp = np.diag(C).astype(np.float64)
    payda = C.sum(1) + C.sum(0) - tp
    return np.where(payda > 0, tp / np.maximum(payda, 1), np.nan)


def miou(C):
    return float(np.nanmean(iou_sinif(C)))


def piksel_dogruluk(C):
    return float(np.diag(C).sum() / C.sum())


def dice_sinif(C):
    tp = np.diag(C).astype(np.float64)
    payda = C.sum(1) + C.sum(0)
    return np.where(payda > 0, 2 * tp / np.maximum(payda, 1), np.nan)
