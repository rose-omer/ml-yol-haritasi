def kimlikler(s):
    """Metni kelime kimliklerine çevirir (jetonlama Ders 0025'in jetonla'sı)."""
    return np.array([SOZLUK.setdefault(w, len(SOZLUK)) for w in jetonla(s)], dtype=np.uint64)


def pencere_ozetleri(ids, boy=12):
    """Her boy kelimelik kayan pencerenin 64 bitlik çok terimli özeti: h = sum_j (id_j + 1) * B^(boy-1-j)."""
    if len(ids) < boy:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(len(ids) - boy + 1, dtype=np.uint64)
    for j in range(boy):
        h = h * np.uint64(1000003) + ids[j:len(ids) - boy + 1 + j] + np.uint64(1)
    return h
