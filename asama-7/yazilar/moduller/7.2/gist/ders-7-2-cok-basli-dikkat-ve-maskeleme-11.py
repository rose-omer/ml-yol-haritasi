# ================================================================ 8
baslik("8. Tümü -inf satır: NaN ve çözümü (sol dolgu)")
uz = [8, 5]
Msol = nedensel_maske(T) & dolgu_maske(uz, T, sol=True)
print("dizi 2 sol dolgu birleşik maske:\n", Msol[1, 0].int())
print("boş satır sayısı (dizi 2):", int((~Msol[1, 0].any(-1)).sum()))
with torch.no_grad():
    y_nan = mha(x, maske=Msol, guvenli=False)
    print("guvenli=False: NaN içeren konum sayısı (dizi 2):",
          int(torch.isnan(y_nan[1]).any(-1).sum()), "/", T)
    # İkinci katman: dolgu satırları anahtar olarak maskeli, ama 0 * NaN = NaN
    y_nan2 = mha(y_nan, maske=Msol, guvenli=False)
    print("ikinci katmandan sonra NaN içeren konum (dizi 2):",
          int(torch.isnan(y_nan2[1]).any(-1).sum()), "/", T,
          "| dizi 1:", int(torch.isnan(y_nan2[0]).any(-1).sum()), "/", T)
    y_ok = mha(mha(x, maske=Msol), maske=Msol)
    print("guvenli=True, iki katman: NaN sayısı =", int(torch.isnan(y_ok).sum()))
    # Çözüm 2: -inf yerine dtype'ın en küçük sonlu değeri
    q_, k_, v_ = mha.bolu(mha.W_q(x)), mha.bolu(mha.W_k(x)), mha.bolu(mha.W_v(x))
    S_ = (q_ @ k_.transpose(-2, -1) / math.sqrt(mha.dk)).masked_fill(~Msol, torch.finfo(x.dtype).min)
    A_ = torch.softmax(S_, -1)
    print("finfo.min ile: NaN =", int(torch.isnan(A_).sum()),
          "| boş satırın ağırlıkları:", A_[1, 0, 0].numpy().round(4))
    o_sdpa = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=Msol)
    print("F.scaled_dot_product_attention (bool maske, True=bak): NaN =",
          int(torch.isnan(o_sdpa).sum()),
          "| boş satırların çıktısı en büyük |değer| =", o_sdpa[1, :, :3].abs().max().item())
