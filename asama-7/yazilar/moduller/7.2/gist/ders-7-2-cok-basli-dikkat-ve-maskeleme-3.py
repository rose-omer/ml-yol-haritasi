# ---------------------------------------------------------------- sınıf
class MultiHeadAttention(nn.Module):
    def __init__(self, d, h, dropout=0.0, bias=False):
        super().__init__()
        assert d % h == 0, "d, h'ye bölünmeli"
        self.d, self.h, self.dk = d, h, d // h
        self.W_q = nn.Linear(d, d, bias=bias)   # h başlığın W_Q^i'leri yan yana
        self.W_k = nn.Linear(d, d, bias=bias)
        self.W_v = nn.Linear(d, d, bias=bias)
        self.W_o = nn.Linear(d, d, bias=bias)
        self.dropout = nn.Dropout(dropout)       # dikkat dropout'u (A üzerinde)

    def bolu(self, x):
        """(B, T, d) -> (B, h, T, dk)"""
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)

    def forward(self, x_q, x_kv=None, maske=None, guvenli=True):
        x_kv = x_q if x_kv is None else x_kv     # None: öz-dikkat; değilse çapraz dikkat
        B, Tq, _ = x_q.shape
        q = self.bolu(self.W_q(x_q))             # (B, h, Tq, dk)
        k = self.bolu(self.W_k(x_kv))            # (B, h, Tk, dk)
        v = self.bolu(self.W_v(x_kv))            # (B, h, Tk, dk)
        S = q @ k.transpose(-2, -1) / math.sqrt(self.dk)   # (B, h, Tq, Tk)
        if maske is not None:
            S = S.masked_fill(~maske, float("-inf"))
        A = torch.softmax(S, dim=-1)
        if maske is not None and guvenli:
            # Tümü maskeli satırda softmax 0/0 = NaN verir; o satırı sıfırla.
            bos = ~maske.any(dim=-1, keepdim=True)
            A = A.masked_fill(bos, 0.0)
        self.son_A = A                           # inceleme için (dropout öncesi)
        A = self.dropout(A)
        O = A @ v                                # (B, h, Tq, dk)
        O = O.transpose(1, 2).contiguous().view(B, Tq, self.d)  # başlıkları birleştir
        return self.W_o(O)
