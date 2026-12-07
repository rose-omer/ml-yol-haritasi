class GQADikkat(nn.Module):
    """RoPE'li nedensel dikkat, h sorgu başı, G anahtar/değer başı (G = h: MHA, G = 1: MQA). Sapma yok."""

    def __init__(self, d, h, G, T_max=4096, b=10000.0):
        super().__init__()
        assert d % h == 0 and h % G == 0
        self.d, self.h, self.G, self.dh, self.r = d, h, G, d // h, h // G
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, G * self.dh, bias=False)
        self.W_v = nn.Linear(d, G * self.dh, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        cos, sin = d7.rope_onbellek(T_max, self.dh, b)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, onb=None, katman=0, ofset=0, pencere=None, genislet="sdpa"):
        B, T, d = x.shape
        q = self.W_q(x).view(B, T, self.h, self.dh).transpose(1, 2)        # (B, h, T, dh)
        k = self.W_k(x).view(B, T, self.G, self.dh).transpose(1, 2)        # (B, G, T, dh)
        v = self.W_v(x).view(B, T, self.G, self.dh).transpose(1, 2)
        cos, sin = self.cos[ofset:ofset + T], self.sin[ofset:ofset + T]
        q, k = d7.rope(q, cos, sin), d7.rope(k, cos, sin)                   # konum: ofset + 0..T-1
        P = 0
        if onb is None:
            K, V = k, v
        else:
            P = onb.uzunluk
            K, V = onb.ekle(katman, k, v)
            pencere = onb.pencere
        Tk = K.size(2)
        maske, nedensel = None, False
        if T > 1:
            if P == 0 and pencere is None:
                nedensel = True
            else:
                i = torch.arange(T, device=x.device)[:, None] + P
                j = torch.arange(Tk, device=x.device)[None, :]
                maske = j <= i
                if pencere:
                    maske &= j > i - pencere
        if genislet == "sdpa":
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=maske, is_causal=nedensel, enable_gqa=self.G != self.h)
        elif genislet == "tekrar":
            o = F.scaled_dot_product_attention(q, K.repeat_interleave(self.r, 1), V.repeat_interleave(self.r, 1),
                                               attn_mask=maske, is_causal=nedensel)
        else:
            o = grup_dikkat(q, K, V, maske, nedensel)
        return self.W_o(o.transpose(1, 2).reshape(B, T, d))
