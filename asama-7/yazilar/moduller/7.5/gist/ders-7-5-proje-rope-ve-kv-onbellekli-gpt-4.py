    def forward(self, idx, hedef=None, onb=None):
        B, T = idx.shape
        of = onb.uzunluk if onb is not None else 0            # yeni token'ların ilk konumu
        x = self.emb(idx)
        cs = None
        if self.poz == "mutlak":
            x = x + self.pos_emb(torch.arange(of, of + T, device=idx.device))
        else:
            cs = (self.cos[of:of + T], self.sin[of:of + T])
        x = self._d(x)
        for l, b in enumerate(self.bloklar):
            x = x + self._d(b.attn(b.norm1(x), cs, onb, l))
            x = x + self._d(b.ffn(b.norm2(x)))
        if onb is not None:
            onb.uzunluk += T
        logit = self.bas(self.son_norm(x))
        if hedef is None:
            return logit
        return logit, F.cross_entropy(logit.float().view(-1, logit.size(-1)), hedef.reshape(-1))
