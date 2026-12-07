class Dikkat(nn.Module):
    """Nedensel çok başlı öz-dikkat; sapma yok (4 d^2 parametre). Konum bilgisi RoPE ile Q ve K'ya girer."""

    def __init__(self, d, h):
        super().__init__()
        self.d, self.h, self.dh = d, h, d // h
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)

    def forward(self, x, cs=None, onb=None, katman=0):
        B, T, d = x.shape
        q, k, v = self.W_qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))   # (B, h, T, dh)
        if cs is not None:
            q, k = d7.rope(q, *cs), d7.rope(k, *cs)
        if onb is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            P = onb.uzunluk
            K, V = onb.ekle(katman, k, v)
            assert T == 1 or P == 0, "ön doldurma boş önbelleğe yapılır"
            if T == 1:
                o = F.scaled_dot_product_attention(q, K, V)                  # tek sorgu: maske gerekmez
            else:
                o = F.scaled_dot_product_attention(q, K, V, is_causal=True)
        return self.W_o(o.transpose(1, 2).reshape(B, T, d))
