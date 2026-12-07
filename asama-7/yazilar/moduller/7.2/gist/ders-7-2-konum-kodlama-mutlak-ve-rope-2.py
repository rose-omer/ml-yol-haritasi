torch.manual_seed(1)
T, d = 10, 64
Q, K = torch.randn(T, d), torch.randn(T, d)
p = torch.arange(T, dtype=torch.float64)
S_tam = rope_karmasik(Q, p) @ rope_karmasik(K, p).T          # tam dizi
onbellek = rope_karmasik(K[:9], p[:9])                        # döndürülmüş anahtarlar
q_yeni = rope_karmasik(Q[9:], torch.tensor([9.0]))            # konum = önbellek boyu = 9
k_yeni = rope_karmasik(K[9:], torch.tensor([9.0]))
satir = q_yeni @ torch.cat([onbellek, k_yeni]).T
print((satir[0] - S_tam[9]).abs().max())                      # 0 ya da ~1e-15
q_hata = rope_karmasik(Q[9:], torch.tensor([0.0]))            # HATA: konum 0
print((q_hata @ torch.cat([onbellek, k_yeni]).T - S_tam[9]).abs().max())   # büyük
