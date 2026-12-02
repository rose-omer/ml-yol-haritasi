def norm_kirp(gradlar, tau, eps=1e-6):
    """Küresel norm tau'dan büyükse bütün gradyanları aynı katsayıyla küçültür (yön korunur)."""
    n = global_norm(gradlar)                       # kırpmadan ÖNCEKİ norm (izlemek için döndürülür)
    katsayi = np.minimum(1.0, tau / (n + eps))     # PyTorch ile aynı: max_norm / (toplam_norm + 1e-6), en çok 1
    return [g * katsayi for g in gradlar], n
