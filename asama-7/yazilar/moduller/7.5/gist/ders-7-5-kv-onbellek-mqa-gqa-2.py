class KVOnbellek:
    """Katman başına ön ayrılmış K ve V tamponu (B, G, kapasite, dh). Anahtar RoPE ile DÖNDÜRÜLMÜŞ saklanır.
    pencere verilirse halka tamponu (kapasite = pencere); nicem=True ise INT8 + (token, grup) başına ölçek."""

    def __init__(self, M, B, G, dh, T_max, aygit, dtype=torch.float32, nicem=False, pencere=None):
        self.nicem, self.pencere, self.uzunluk = nicem, pencere, 0
        self.kap = pencere if pencere else T_max
        kd = torch.int8 if nicem else dtype
        sek = (B, G, self.kap, dh)
        self.K = [torch.zeros(sek, dtype=kd, device=aygit) for _ in range(M)]
        self.V = [torch.zeros(sek, dtype=kd, device=aygit) for _ in range(M)]
        self.sK = [torch.ones(B, G, self.kap, 1, device=aygit) for _ in range(M)] if nicem else None
        self.sV = [torch.ones(B, G, self.kap, 1, device=aygit) for _ in range(M)] if nicem else None

    def bayt(self):
        t = self.K + self.V + (self.sK + self.sV if self.nicem else [])
        return sum(x.numel() * x.element_size() for x in t)

    def _yaz(self, tampon, olcek, x, yer):
        if self.nicem:
            s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
            tampon[:, :, yer] = (x / s).round().clamp(-127, 127).to(torch.int8)
            olcek[:, :, yer] = s
        else:
            tampon[:, :, yer] = x

    def _oku(self, tampon, olcek, n):
        x = tampon[:, :, :n]
        return x.float() * olcek[:, :, :n] if self.nicem else x

    def ekle(self, l, k, v):
        """k, v: (B, G, T, dh), yeni token'lar. Dönen: dikkatin okuyacağı K, V."""
        T, P = k.size(2), self.uzunluk
        sk = self.sK[l] if self.nicem else None
        sv = self.sV[l] if self.nicem else None
        if self.pencere is None:
            yer = slice(P, P + T)
            self._yaz(self.K[l], sk, k, yer)
            self._yaz(self.V[l], sv, v, yer)
            return self._oku(self.K[l], sk, P + T), self._oku(self.V[l], sv, P + T)
        W = self.pencere
        assert T == 1 or P == 0, "pencereli önbellekte ön doldurma boş önbelleğe yapılır"
        yer = (torch.arange(P, P + T, device=k.device)[-W:]) % W        # mutlak konum mod W
        self._yaz(self.K[l], sk, k[:, :, -W:], yer)
        self._yaz(self.V[l], sv, v[:, :, -W:], yer)
        if T > 1:
            return k, v                                                # ön doldurma: taze K, V (bant maskesiyle)
        n = min(P + 1, W)
        return self._oku(self.K[l], sk, n), self._oku(self.V[l], sv, n)
