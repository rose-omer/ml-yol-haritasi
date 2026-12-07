# ================================================================ 2
baslik("2. Şekil dönüşümü: view/transpose ile tek çarpım = başlık başlık döngü")
B, T, d, h = 2, 5, 12, 3
dk = d // h
mha = MultiHeadAttention(d, h)
x = torch.randn(B, T, d)
with torch.no_grad():
    q = mha.W_q(x)
    print("x:", tuple(x.shape), "-> W_q(x):", tuple(q.shape),
          "-> view:", tuple(q.view(B, T, h, dk).shape),
          "-> transpose(1,2):", tuple(mha.bolu(q).shape))
    S = mha.bolu(q) @ mha.bolu(mha.W_k(x)).transpose(-2, -1)
    print("skor S:", tuple(S.shape))
    y = mha(x)
    # Döngü: i. başlık W_Q'nun i. sütun bloğunu (dk sütun) kullanır.
    Wq, Wk, Wv, Wo = (l.weight.T for l in (mha.W_q, mha.W_k, mha.W_v, mha.W_o))
    bas = []
    for i in range(h):
        s = slice(i * dk, (i + 1) * dk)
        Qi, Ki, Vi = x @ Wq[:, s], x @ Wk[:, s], x @ Wv[:, s]
        bas.append(torch.softmax(Qi @ Ki.transpose(-2, -1) / math.sqrt(dk), -1) @ Vi)
    y_dongu = torch.cat(bas, dim=-1) @ Wo
print(f"en büyük fark (döngü - toplu): {maxfark(y, y_dongu):.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if maxfark(y, y_dongu) < EPS else 'KALDI'}")
print("transpose sonrası contiguous mi?", mha.bolu(q).is_contiguous(),
      "| transpose+contiguous sonrası:", mha.bolu(q).transpose(1, 2).contiguous().is_contiguous())
