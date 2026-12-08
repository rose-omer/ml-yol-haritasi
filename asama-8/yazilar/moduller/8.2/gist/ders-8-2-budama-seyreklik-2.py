def huffman_uzunluk(sayim):
    """Huffman kod uzunlukları. sayim: {simge: adet}. Dönüş: {simge: bit}."""
    if len(sayim) == 1:
        return {s: 1 for s in sayim}
    yigin = [(n, i, [s]) for i, (s, n) in enumerate(sorted(sayim.items()))]
    heapq.heapify(yigin)
    uzunluk = {s: 0 for s in sayim}
    sira = len(yigin)
    while len(yigin) > 1:
        n1, _, s1 = heapq.heappop(yigin)      # en az iki ağırlığı birleştir
        n2, _, s2 = heapq.heappop(yigin)
        for s in s1 + s2:
            uzunluk[s] += 1                     # birleşen her yaprak bir düzey derinleşir
        heapq.heappush(yigin, (n1 + n2, sira, s1 + s2))
        sira += 1
    return uzunluk
