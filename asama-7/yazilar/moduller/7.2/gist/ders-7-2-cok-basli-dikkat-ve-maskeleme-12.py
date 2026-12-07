# ================================================================ 9
baslik("9. Paketlenmiş dizi: belge sınırı maskesi")
belge = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2]])
Mb = belge_maske(belge)
print("belge maskesi (1 = bakabilir):\n", Mb[0, 0].int())
with torch.no_grad():
    yp = mha(x1, maske=Mb)
    parca = [mha(x1[:, belge[0] == b], maske=nedensel_maske(int((belge[0] == b).sum())))[0]
             for b in belge[0].unique()]
    yp_ayri = torch.cat(parca)
    yp_yalniz_nedensel = mha(x1, maske=nedensel_maske(T))
g = maxfark(yp[0], yp_ayri)
print(f"paket + belge maskesi - belgeler ayrı ayrı = {g:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print(f"yalnız nedensel maske (belge sınırı yok): fark = {maxfark(yp_yalniz_nedensel[0], yp_ayri):.2e}")
