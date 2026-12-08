# ================================================================ 7
baslik("7. Dolgu maskesi ve nedensel maskeyle birleştirme (sağ dolgu)")
uz = [8, 5]
xp = x.clone()
xp[1, 5:] = 1e3                                   # dolgu konumlarına çöp değer
Mpad = dolgu_maske(uz, T)                         # (2, 1, 1, 8)
Mbir = nedensel_maske(T) & Mpad                   # broadcast -> (2, 1, 8, 8)
print("şekiller: nedensel", tuple(nedensel_maske(T).shape), "dolgu", tuple(Mpad.shape),
      "birleşik", tuple(Mbir.shape))
print("dizi 2 birleşik maske (1 = bakabilir):\n", Mbir[1, 0].int())
with torch.no_grad():
    yb = mha(xp, maske=Mbir)
    ytek = mha(xp[1:, :5], maske=nedensel_maske(5))
g = maxfark(yb[1, :5], ytek[0])
print(f"dizi 2 gerçek konumlar: batch içi - tek başına = {g:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
with torch.no_grad():
    yn = mha(xp, maske=nedensel_maske(T))
print(f"yalnız nedensel maske (dolgu maskesi yok): fark = {maxfark(yn[1, :5], ytek[0]):.2e}")
print("not: sağ dolguda nedensel maske gerçek konumları zaten korur; "
      "dolgu satırları kayıpta atılır.")
with torch.no_grad():
    yb_cift = mha(xp, maske=Mpad)                 # çift yönlü + dolgu maskesi
    ytek_cift = mha(xp[1:, :5])                   # çift yönlü, dizi tek başına
    yb_cift_maskesiz = mha(xp)                    # çift yönlü, maske yok
g = maxfark(yb_cift[1, :5], ytek_cift[0])
print(f"çift yönlü + dolgu maskesi: fark = {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print(f"çift yönlü, dolgu maskesi yok: fark = {maxfark(yb_cift_maskesiz[1, :5], ytek_cift[0]):.2e}")
