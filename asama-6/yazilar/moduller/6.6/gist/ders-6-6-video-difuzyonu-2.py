def bolum3():
    baslik("3. einops testleri ve ayrıştırılmış dikkat = maskeli tam dikkat (float64)")
    tohum_sabitle(0)
    B, Fk, Hh, Ww, C = 2, 4, 3, 5, 6
    x = torch.randn(B, Fk, Hh, Ww, C, dtype=torch.float64)
    S = Hh * Ww
    xs = rearrange(x, "b f h w c -> (b f) (h w) c")
    xt = rearrange(x, "b f h w c -> (b h w) f c")
    print(f"x şekli {tuple(x.shape)}; uzay görünümü {tuple(xs.shape)} = (B F, H W, C); zaman görünümü {tuple(xt.shape)} = (B H W, F, C)")
    geri_s = rearrange(xs, "(b f) (h w) c -> b f h w c", b=B, f=Fk, h=Hh)
    geri_t = rearrange(xt, "(b h w) f c -> b f h w c", b=B, h=Hh, w=Ww)
    print(f"gidiş-dönüş farkı: uzay {float((geri_s - x).abs().max()):.1e}; zaman {float((geri_t - x).abs().max()):.1e}")
    # elle indeksleme ile karşılaştırma
    b, f, h, w = 1, 2, 1, 3
    print(f"indeks kontrolü: xs[b F + f, h W + w] == x[b, f, h, w]: {bool(torch.equal(xs[b * Fk + f, h * Ww + w], x[b, f, h, w]))}; "
          f"xt[(b H + h) W + w, f] == x[b, f, h, w]: {bool(torch.equal(xt[(b * Hh + h) * Ww + w, f], x[b, f, h, w]))}")
    yanlis = x.reshape(B * S, Fk, C)                       # reshape ile 'zaman görünümü': (b f h w c) belleğinde f ekseni h w'den önce gelir
    print(f"hata gösterimi: x.reshape(B H W, F, C) şekli {tuple(yanlis.shape)} = doğru zaman görünümüyle aynı; "
          f"değerler farklı: en büyük fark {float((yanlis - xt).abs().max()):.2f}; yanlis[0, :, 0] = {np.round(yanlis[0, :, 0].numpy(), 2).tolist()} "
          f"(kare 0..3 değil, bellekte ardışık değerler)")
    # uzay dikkati = aynı kare maskesiyle tam dikkat
    xf = rearrange(x, "b f h w c -> b (f h w) c")
    kare = torch.arange(Fk).repeat_interleave(S)
    konum = torch.arange(S).repeat(Fk)
    m_uzay = kare[:, None] == kare[None, :]
    m_zaman = konum[:, None] == konum[None, :]
    yu = rearrange(ham_dikkat(xs), "(b f) (h w) c -> b (f h w) c", b=B, f=Fk, h=Hh)
    yz = rearrange(ham_dikkat(xt), "(b h w) f c -> b (f h w) c", b=B, h=Hh, w=Ww)
    print(f"uzay dikkati - maskeli tam dikkat (aynı kare): {float((yu - ham_dikkat(xf, m_uzay)).abs().max()):.1e}")
    print(f"zaman dikkati - maskeli tam dikkat (aynı konum): {float((yz - ham_dikkat(xf, m_zaman)).abs().max()):.1e}")
    print(f"tam dikkat maskesi: izinli çift sayısı (F S)^2 = {(Fk * S) ** 2}; uzay maskesi {int(m_uzay.sum())} = F S^2 = {Fk * S * S}; zaman maskesi {int(m_zaman.sum())} = S F^2 = {S * Fk * Fk}")
    # iki adımın erişimi: boolean matris çarpımı
    erisim = (m_zaman.double() @ m_uzay.double()) > 0
    print(f"iki adımlı erişim (zaman maskesi x uzay maskesi): doluluk {float(erisim.double().mean()):.3f} (1 = her token her tokene ulaşır)")
    sira_yok = (m_uzay.double() @ m_uzay.double()) > 0
    print(f"uzay-uzay iki adım: doluluk {float(sira_yok.double().mean()):.3f} (= 1/F = {1 / Fk:.3f}: kareler arası bilgi akmaz)")
    # tek adımlı çapraz kontrol: zaman -> uzay sırası da tam erişim
    print(f"zaman-uzay sırası: doluluk {float(((m_uzay.double() @ m_zaman.double()) > 0).double().mean()):.3f}")
