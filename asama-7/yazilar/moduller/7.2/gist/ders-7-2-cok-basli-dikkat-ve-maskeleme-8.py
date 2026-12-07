# ================================================================ 5
baslik("5. Sızıntı testi: gelecek token değişince geçmiş çıktılar değişmez")
torch.manual_seed(1)
B, T, d, h = 2, 8, 32, 4
mha = MultiHeadAttention(d, h).eval()
x = torch.randn(B, T, d)
t0 = 5
x2 = x.clone()
x2[:, t0:] = torch.randn(B, T - t0, d)          # t0 ve sonrası değişti
with torch.no_grad():
    yN, yN2 = mha(x, maske=nedensel_maske(T)), mha(x2, maske=nedensel_maske(T))
    yC, yC2 = mha(x), mha(x2)                    # maskesiz (çift yönlü)
gN = maxfark(yN[:, :t0], yN2[:, :t0])
gC = maxfark(yC[:, :t0], yC2[:, :t0])
print(f"nedensel: konum < {t0} en büyük fark = {gN:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if gN < EPS else 'KALDI'}")
print(f"nedensel: konum >= {t0} en büyük fark = {maxfark(yN[:, t0:], yN2[:, t0:]):.2e} (değişmesi beklenir)")
print(f"maskesiz: konum < {t0} en büyük fark = {gC:.2e} (sızıntı var)")


def bagimlilik(mha, x, maske):
    """D[t, s] = ||d y_t / d x_s||_F (B=1). Nedenselde s > t için 0 olmalı."""
    T = x.shape[1]
    J = torch.autograd.functional.jacobian(lambda z: mha(z, maske=maske)[0], x)[:, :, 0]
    return J.pow(2).sum(dim=(1, 3)).sqrt()      # (T, T)


x1 = x[:1].clone()
D_n = bagimlilik(mha, x1, nedensel_maske(T))
D_c = bagimlilik(mha, x1, None)
ust = D_n.triu(1)
print(f"Jacobian: nedensel üst üçgen en büyük = {ust.max().item():.2e}, "
      f"alt üçgen (köşegen dahil) en küçük = {D_n[nedensel_maske(T)].min().item():.2e}; "
      f"maskesiz üst üçgen en küçük = {D_c.triu(1)[D_c.triu(1) > 0].min().item():.2e}")
