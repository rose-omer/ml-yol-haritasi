def ptr(p):
    return np.intp(p)


def meta_dizisi(img, strides):
    return cp.asarray(np.array([[img // s, s] for s in strides], dtype=np.int32).ravel())


def cekirdekleri_calistir(dist_p, cls_p, kutu_p, skor_p, kimlik_p, tab_p, batch, n, nc, meta, nlev):
    """İki çekirdek: (1) çıpa tablosu (çalışma alanına), (2) kutu çözme. Geçerli CuPy akışında çalışır."""
    K_TAB(((n + 255) // 256,), (256,), (ptr(tab_p), ptr(meta.data.ptr), np.int32(nlev), np.int32(n)))
    top = batch * n
    K_COZ(((top + 255) // 256,), (256,),
          (ptr(dist_p), ptr(cls_p), ptr(tab_p), ptr(kutu_p), ptr(skor_p), ptr(kimlik_p),
           np.int32(n), np.int32(nc), np.int32(top)))
