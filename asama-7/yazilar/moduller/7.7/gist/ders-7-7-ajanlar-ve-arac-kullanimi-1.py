c := sistem + örnekler + "Soru: ..."
for t = 1 .. T_max:
    y := model(c + "Düşünce:")              # bir düşünce ve bir eylem
    (düşünce, araç, girdi) := ayrıştır(y)
    if araç = bitir:            dön girdi          # durma 1
    if araç geçersiz:           o := "HATA: ..."   # hata da gözlemdir
    elif araç yan etkili ve onay yok: o := "İZİN VERİLMEDİ"
    else:                       o := araç(girdi)   # hata ise "HATA: ..."
    c := c + düşünce + eylem + "Gözlem: " + o
dön yok                                              # durma 2: adım sınırı
