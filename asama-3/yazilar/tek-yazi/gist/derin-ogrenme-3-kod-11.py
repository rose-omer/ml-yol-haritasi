opt.zero_grad(set_to_none=True)                                 # 1) eski gradyanı temizle
z = model(xb)                                                   # 2) ileri geçiş (graf kurulur)
kayip = kayip_fn(z, yb)                                         # 3) skaler kayıp
kayip.backward()                                                # 4) geri geçiş: .grad dolar
opt.step()                                                      # 5) parametreleri güncelle
