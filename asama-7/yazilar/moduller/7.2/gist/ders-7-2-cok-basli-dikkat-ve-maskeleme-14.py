# ================================================================ 11
baslik("11. nn.MultiheadAttention ile sayısal karşılaştırma")
B, T, d, h = 2, 8, 32, 4
ref = nn.MultiheadAttention(d, h, bias=False, batch_first=True).eval()
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([mha.W_q.weight, mha.W_k.weight, mha.W_v.weight]))
    ref.out_proj.weight.copy_(mha.W_o.weight)
uz = [8, 5]
Mbir = nedensel_maske(T) & dolgu_maske(uz, T)
with torch.no_grad():
    y_biz = mha(x, maske=Mbir)
    A_biz = mha.son_A
    # PyTorch kuralı TERS: attn_mask ve key_padding_mask'te True = "BAKMA".
    y_ref, A_ref = ref(x, x, x, attn_mask=~nedensel_maske(T),
                       key_padding_mask=~dolgu_maske(uz, T)[:, 0, 0],
                       need_weights=True, average_attn_weights=False)
gy = maxfark(y_biz, y_ref)
gA = maxfark(A_biz, A_ref)
print(f"öz-dikkat (nedensel + dolgu): çıktı farkı {gy:.2e}, dikkat farkı {gA:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if max(gy, gA) < EPS else 'KALDI'}")
with torch.no_grad():
    yc_ref, _ = ref(xq, bellek, bellek, need_weights=False)
g = maxfark(yc, yc_ref)
print(f"çapraz dikkat: çıktı farkı {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
with torch.no_grad():
    q_, k_, v_ = mha.bolu(mha.W_q(x)), mha.bolu(mha.W_k(x)), mha.bolu(mha.W_v(x))
    o = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=Mbir)
    y_sdpa = mha.W_o(o.transpose(1, 2).reshape(B, T, d))
    o2 = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
    y_sdpa2 = mha.W_o(o2.transpose(1, 2).reshape(B, T, d))
g1 = maxfark(y_biz, y_sdpa)
g2 = maxfark(mha(x, maske=nedensel_maske(T)), y_sdpa2)
print(f"F.scaled_dot_product_attention (bool, True=bak): fark {g1:.2e}; "
      f"is_causal=True: fark {g2:.2e}  eşik {EPS:.0e}: "
      f"{'GEÇTİ' if max(g1, g2) < EPS else 'KALDI'}")
