olcekleyici.scale(kayip).backward()               # 1) kaybı ölçekle, 2) geri yay (gradyanlar ölçekli)
olcekleyici.unscale_(opt)                         # 3) gradyanları gerçek ölçeğe döndür (float32 parametreler üzerinde)
gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # kırpma, ölçek geri alındıktan sonra
olcekleyici.step(opt)                             # 4) inf/NaN varsa opt.step() atlanır
olcekleyici.update()                              # 5) ölçeği güncelle (inf: yarıya; uzun süre sorunsuz: ikiye)
