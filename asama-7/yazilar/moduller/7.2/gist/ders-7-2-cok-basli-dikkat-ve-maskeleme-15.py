# ================================================================ 12
baslik("12. Dikkat dropout'u")
torch.manual_seed(3)
mdo = MultiHeadAttention(d, h, dropout=0.1)
with torch.no_grad():
    for lin, kaynak in zip((mdo.W_q, mdo.W_k, mdo.W_v, mdo.W_o),
                           (mha.W_q, mha.W_k, mha.W_v, mha.W_o)):
        lin.weight.copy_(kaynak.weight)
    mdo.train()
    S_ = torch.softmax(torch.randn(1, h, T, T), -1)
    Ad = mdo.dropout(S_)
    print("eğitim modu, p=0.1: sıfırlanan oran =", round((Ad == 0).double().mean().item(), 4),
          "| tutulanların ölçeği =", round((Ad[Ad > 0] / S_[Ad > 0]).mean().item(), 4),
          "(1/q =", round(1 / 0.9, 4), ")")
    print("tek örnekte satır toplamları (1'den sapar):", Ad[0, 0].sum(-1).numpy().round(3))
    cok = torch.stack([mdo.dropout(S_) for _ in range(20000)]).mean(0)
    print(f"20000 örnek ortalaması - A en büyük fark: {maxfark(cok, S_):.4f} (beklenen değer A)")
    mdo.eval()
    e1, e2 = mdo(x, maske=nedensel_maske(T)), mdo(x, maske=nedensel_maske(T))
    print(f"değerlendirme modu: iki çağrı farkı {maxfark(e1, e2):.2e}, "
          f"dropoutsuz modelle fark {maxfark(e1, mha(x, maske=nedensel_maske(T))):.2e}")
