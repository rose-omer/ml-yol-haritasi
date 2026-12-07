# ================================================================ 10
baslik("10. Öz-dikkat ve çapraz dikkat")
torch.manual_seed(2)
xq = torch.randn(2, 4, 32)          # kod çözücü: Tq = 4
bellek = torch.randn(2, 6, 32)      # kodlayıcı çıktısı: Tk = 6
with torch.no_grad():
    yc = mha(xq, bellek)
print("çapraz dikkat: sorgu", tuple(xq.shape), "bellek", tuple(bellek.shape),
      "-> çıktı", tuple(yc.shape), "| A", tuple(mha.son_A.shape))
