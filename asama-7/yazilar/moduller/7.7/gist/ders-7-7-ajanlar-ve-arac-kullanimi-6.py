def otomat(durum, c):
    """JSON çağrı dilinin karakter düzeyinde otomatı. durum: ('l1', i) | ('ad', önek) | ('l2', i) | ('s',) | ('l3', i) | ('bitti',)."""
    k = durum[0]
    if k == "l1":
        i = durum[1]
        return (("l1", i + 1) if i + 1 < len(L1) else ("ad", "")) if c == L1[i] else None
    if k == "ad":
        p = durum[1]
        if c == '"' and p in ADLAR:
            return ("l2", 1)
        return ("ad", p + c) if any(a.startswith(p + c) for a in ADLAR) else None
    if k == "l2":
        i = durum[1]
        return (("l2", i + 1) if i + 1 < len(L2) else ("s",)) if c == L2[i] else None
    if k == "s":
        if c == '"':
            return ("l3", 1)
        return None if (c == "\\" or ord(c) < 32 or c == "�") else ("s",)
    if k == "l3":
        return ("bitti",) if c == L3[1] else None
    return None
