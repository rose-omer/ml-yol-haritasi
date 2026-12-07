def ap_elle(sk, tp, n_gt):
    """sk: azalan skorlu tespitler için doğru/yanlış (tp: 1/0). 101 noktalı AP (COCO tanımı)."""
    tpc = np.cumsum(tp)
    fpc = np.cumsum(1 - np.array(tp))
    rc = tpc / n_gt
    pr = tpc / (tpc + fpc)
    for i in range(len(pr) - 2, -1, -1):                    # sağdan sola en büyük: tek yönlü azalan zarf
        pr[i] = max(pr[i], pr[i + 1])
    r101 = np.linspace(0, 1, 101)
    ap_ = 0.0
    for r_ in r101:
        k = np.searchsorted(rc, r_, side="left")
        ap_ += pr[k] if k < len(pr) else 0.0
    return ap_ / 101, rc, pr
