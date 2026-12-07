def blok_maskesi(ids):
    """Alt cümle dikkat maskesi: iki belirteç yalnız aynı ayraç bloğundaysa birbirine bakar (kendine her zaman).
    Blok = bir ayraçtan sonraki belirteçler ve onları kapatan ayraç. [CLS] ve son [SEP] tek başına kalır."""
    n = len(ids)
    blok = np.zeros(n, int)
    b = 0
    for i, t in enumerate(ids):
        blok[i] = b
        if t in OZEL:
            b += 1
    m = blok[:, None] == blok[None, :]
    m[0, :] = False; m[:, 0] = False; m[n - 1, :] = False; m[:, n - 1] = False
    m |= np.eye(n, dtype=bool)
    return m
