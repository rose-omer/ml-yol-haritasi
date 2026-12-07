def duzenleme(a, b):
    """Levenshtein uzaklığı (ikame, silme, ekleme maliyeti 1); a, b dizgi ya da liste."""
    D = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int64)
    D[:, 0] = np.arange(len(a) + 1)
    D[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(D[-1, -1])

def cer(ref, hip):
    return duzenleme(ref, hip) / max(len(ref), 1)

def wer(ref, hip):
    r, h = ref.split(), hip.split()
    return duzenleme(r, h) / max(len(r), 1)

def tr_kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()

def tr_buyuk(s):
    return s.replace("i", "İ").replace("ı", "I").upper()

def fold(s):
    """Türkçe harfleri ASCII karşılığına katlar (sözlükte olmayan harflerin en iyi durumu)."""
    tablo = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return s.translate(tablo)
