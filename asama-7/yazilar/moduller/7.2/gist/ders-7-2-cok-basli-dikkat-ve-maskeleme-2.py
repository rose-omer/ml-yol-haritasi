# ---------------------------------------------------------------- maskeler
# Kural: maske bool; True = "bu sorgu bu anahtara bakabilir".
def nedensel_maske(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))          # (T, T)


def dolgu_maske(uzunluklar, T, sol=False):
    """Anahtar maskesi (B, 1, 1, T). sol=True: dolgu dizinin başında."""
    j = torch.arange(T)[None, :]                                    # (1, T)
    L = torch.tensor(uzunluklar)[:, None]                           # (B, 1)
    gercek = j >= (T - L) if sol else j < L                         # (B, T)
    return gercek[:, None, None, :]


def belge_maske(belge_no):
    """Paketlenmiş dizi: aynı belge VE nedensel. belge_no (B, T) -> (B, 1, T, T)."""
    ayni = belge_no[:, :, None] == belge_no[:, None, :]             # (B, T, T)
    T = belge_no.shape[1]
    return (ayni & nedensel_maske(T))[:, None]
