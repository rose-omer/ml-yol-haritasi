    @classmethod
    def gptden(cls, gpt, G, yontem="ortalama", dropout=0.0, tohum=0):
        """Ders 0008 GPT'sinden G anahtar/değer başlı model. yontem: 'ortalama' (GQA makalesi, Şekil 1), 'ilk', 'rastgele'."""
        c = gpt.cfg
        d, h, M = c["d"], c["h"], c["M"]
        dh, r = d // h, h // G
        h_ff = gpt.bloklar[0].ffn.W1.out_features
        m = cls(c["V"], d, h, M, G, h_ff, dropout).to(gpt.emb.weight.device)
        gen = torch.Generator().manual_seed(tohum)
        with torch.no_grad():
            m.emb.weight.copy_(gpt.emb.weight)
            m.son_norm.g.copy_(gpt.son_norm.g)
            for a, b in zip(m.bloklar, gpt.bloklar):
                a.norm1.g.copy_(b.norm1.g)
                a.norm2.g.copy_(b.norm2.g)
                for ad in ("W1", "W2", "W3"):
                    getattr(a.ffn, ad).weight.copy_(getattr(b.ffn, ad).weight)
                Wq, Wk, Wv = b.attn.W_qkv.weight.split(d, 0)
                a.attn.W_q.weight.copy_(Wq)
                a.attn.W_o.weight.copy_(b.attn.W_o.weight)
                for W, hedef in ((Wk, a.attn.W_k), (Wv, a.attn.W_v)):
                    Wb = W.reshape(G, r, dh, d)                              # satır = baş * dh + j; baş = grup * r + k
                    if yontem == "ortalama":
                        yeni = Wb.mean(1)
                    elif yontem == "ilk":
                        yeni = Wb[:, 0]
                    else:
                        yeni = (torch.randn(G, dh, d, generator=gen) * 0.02).to(W.device)
                    hedef.weight.copy_(yeni.reshape(G * dh, d))
        return m
