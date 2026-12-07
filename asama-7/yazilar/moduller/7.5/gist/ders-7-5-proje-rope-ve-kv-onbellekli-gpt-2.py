class KVOnbellek:
    """Katman başına ön ayrılmış K ve V tamponu (B, h, kapasite, dh). Anahtar RoPE ile DÖNDÜRÜLMÜŞ saklanır."""

    def __init__(self, M, B, h, dh, kapasite, aygit, dtype=torch.float32):
        sek = (B, h, kapasite, dh)
        self.K = [torch.zeros(sek, dtype=dtype, device=aygit) for _ in range(M)]
        self.V = [torch.zeros(sek, dtype=dtype, device=aygit) for _ in range(M)]
        self.uzunluk = 0

    def bayt(self):
        return sum(t.numel() * t.element_size() for t in self.K + self.V)

    def ekle(self, l, k, v):
        P, T = self.uzunluk, k.size(2)
        self.K[l][:, :, P:P + T] = k
        self.V[l][:, :, P:P + T] = v
        return self.K[l][:, :, :P + T], self.V[l][:, :, :P + T]
