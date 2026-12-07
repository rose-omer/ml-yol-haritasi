Cc, h, Kc = 8, 3, 5
fc = nn.Linear(Cc * h * h, Kc).double()
conv = nn.Conv2d(Cc, Kc, h).double()
with torch.no_grad():
    conv.weight.copy_(fc.weight.reshape(Kc, Cc, h, h))        # C-sıralı açma: (kanal, satır, sütun)
    conv.bias.copy_(fc.bias)
x = torch.randn(1, Cc, 7, 7, dtype=torch.float64)
harita = conv(x)
