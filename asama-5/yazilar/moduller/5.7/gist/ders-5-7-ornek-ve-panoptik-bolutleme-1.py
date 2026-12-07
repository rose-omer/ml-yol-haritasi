def rle_kodla(m):
    """İkili maske (H,W) -> COCO RLE sayıları: sütun-öncelikli (Fortran) akış, 0 ile başlayan koşular."""
    v = np.asarray(m, bool).ravel(order="F")
    if v.size == 0:
        return [0]
    sinir = np.flatnonzero(v[1:] != v[:-1]) + 1
    kes = np.concatenate([[0], sinir, [v.size]])
    sayilar = np.diff(kes).tolist()
    return sayilar if not v[0] else [0] + sayilar

def rle_coz(sayilar, h, w):
    v = np.zeros(h * w, bool)
    poz, deger = 0, False
    for c in sayilar:
        if deger:
            v[poz:poz + c] = True
        poz += c
        deger = not deger
    return v.reshape((h, w), order="F")

def birler(sayilar):
    poz, aralik = 0, []
    for i, c in enumerate(sayilar):
        if i % 2 == 1 and c > 0:
            aralik.append((poz, poz + c))
        poz += c
    return aralik

def kesisim_rle(a, b):
    """İki RLE'nin kesişim alanı: bire-bir koşu aralıklarının iki işaretçili taranması (çözmeden)."""
    A, B = birler(a), birler(b)
    i = j = t = 0
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if hi > lo:
            t += hi - lo
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return t

def maske_iou_rle(a, b, kalabalik=False):
    k = kesisim_rle(a, b)
    aa, ab = alan_rle(a), alan_rle(b)
    u = aa if kalabalik else aa + ab - k      # pycocotools: kalabalık GT'de payda tespitin alanı
    return k / u if u > 0 else 0.0
