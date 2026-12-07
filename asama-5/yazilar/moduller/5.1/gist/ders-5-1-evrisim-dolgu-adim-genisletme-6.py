# ------------------------------------------------------------------ 5
print("\n=== 5. 1x1 evrişim = her pikselde aynı doğrusal katman ===")
x5 = torch.randn(2, 16, 5, 6, dtype=torch.float64)
conv1 = nn.Conv2d(16, 8, kernel_size=1, dtype=torch.float64)
lin = nn.Linear(16, 8, dtype=torch.float64)
with torch.no_grad():
    lin.weight.copy_(conv1.weight[:, :, 0, 0])       # (8, 16, 1, 1) -> (8, 16)
    lin.bias.copy_(conv1.bias)
y_conv = conv1(x5)                                   # (2, 8, 5, 6)
y_lin = lin(x5.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)   # kanalı sona al, Linear, geri çevir
print("şekiller:", tuple(y_conv.shape), tuple(y_lin.shape))
print(f"en büyük fark: {(y_conv - y_lin).abs().max().item():.2e}  (eşik 1e-12 ->",
      "GEÇTİ)" if (y_conv - y_lin).abs().max().item() < 1e-12 else "KALDI)")
y_mat = (conv1.weight[:, :, 0, 0] @ x5.reshape(2, 16, -1) + conv1.bias[:, None]).reshape(2, 8, 5, 6)
print(f"matris çarpımı (C_out x C_in) @ (C_in x HW) ile fark: {(y_conv - y_mat).abs().max().item():.2e}")
