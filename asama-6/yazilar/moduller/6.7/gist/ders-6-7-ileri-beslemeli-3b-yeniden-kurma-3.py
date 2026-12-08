z_arg = Gd[cost.argmax(0)]
derinlik_olc(z_arg, "argmax")
sonuc = {}
for tau in (1.0, 4.0, 16.0):
    pr = torch.softmax(tau * cost, 0)
    zs = (pr * Gd[:, None, None]).sum(0)                                   # (6): V = softmax(C) G
    derinlik_olc(zs, f"softmax, sıcaklık {tau:g}")
    sonuc[tau] = (pr, zs)
