# ================================================================ 6
baslik("6. Öğretmen zorlaması: tek geçişte T tahmin = T ayrı önek geçişi")
with torch.no_grad():
    y_tum = mha(x1, maske=nedensel_maske(T))     # bir geçiş, T konum
    y_tek = torch.stack([mha(x1[:, :t + 1], maske=nedensel_maske(t + 1))[0, t]
                         for t in range(T)])     # T geçiş, her biri son konum
g = maxfark(y_tum[0], y_tek)
print(f"en büyük fark = {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print("toplam skor sayısı: paralel", T * T, "| önek geçişleri", sum((t + 1) ** 2 for t in range(T)))
