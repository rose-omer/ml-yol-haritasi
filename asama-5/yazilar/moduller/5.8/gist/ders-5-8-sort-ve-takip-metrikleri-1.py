def iliskilendir(iz_kutu, tespit, esik):
    """Satır = iz, sütun = tespit. Maliyet 1-IoU; Macar (Ders 0018); IoU < esik olan çiftler atılır.
    Dönüş: eşleşen (iz, tespit) çiftleri, eşleşmeyen izler, eşleşmeyen tespitler."""
    n, m = len(iz_kutu), len(tespit)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    iou = iou_matris(iz_kutu, tespit)
    es = macar_n3(1.0 - iou)[0]
    cift = [(i, int(es[i])) for i in range(n) if es[i] >= 0 and iou[i, es[i]] >= esik]
    kul_i = {i for i, _ in cift}; kul_j = {j for _, j in cift}
    return cift, [i for i in range(n) if i not in kul_i], [j for j in range(m) if j not in kul_j]
