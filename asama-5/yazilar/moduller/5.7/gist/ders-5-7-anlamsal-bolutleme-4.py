girdi = torch.ones(1, 1, 8)
print("girdi: 8 tane 1; çekirdek: hepsi 1; stride 2 (her çıkış noktasına düşen çekirdek adımı sayısı = örtüşme)")
desen = {}
for k in (2, 3, 4):
    wk = torch.ones(1, 1, k)
    o = F.conv_transpose1d(girdi, wk, stride=2)[0, 0].numpy().astype(int)
    desen[k] = o
    print(f"  k={k}: çıkış boyu {len(o)}  örtüşme: {o.tolist()}")
