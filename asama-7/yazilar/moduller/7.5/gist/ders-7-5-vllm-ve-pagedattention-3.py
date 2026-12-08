def ileri(self, isler, blok_dongusu=False):
    """isler: [(dizi, n_yeni)]. Her dizi için tok[n_onb : n_onb + n_yeni] işlenir, K ve V bloklara yazılır.
    Döner: her işin son token logiti (V,). Tek ileri geçişte ön doldurma ve kod çözme karışık olabilir."""
    m, B = self.m, self.B
    ids, pos, blk, ofs, kes = [], [], [], [], []
    for dizi, n in isler:
        self.yon.ayir(dizi, dizi.n_onb + n)
        for t in range(dizi.n_onb, dizi.n_onb + n):
            ids.append(dizi.tok[t]); pos.append(t)
            blk.append(dizi.tablo[t // B]); ofs.append(t % B)
        kes.append(len(ids))
    self._kopyalari_uygula()
    ids, pos, blk, ofs = (torch.tensor(a, device=AYGIT) for a in (ids, pos, blk, ofs))
    x = m.emb(ids)                                # (N, d)
    for l, b in enumerate(m.bloklar):
        a = b.attn
        hh = b.norm1(x)
        cos, sin = a.cos[pos][:, None, :], a.sin[pos][:, None, :]
        q = a.W_q(hh).view(-1, self.h, self.dh)
        k = a.W_k(hh).view(-1, self.G, self.dh)
        v = a.W_v(hh).view(-1, self.G, self.dh)
        q = q * cos + d7.dondur_yari(q) * sin
        k = k * cos + d7.dondur_yari(k) * sin     # anahtar RoPE ile döndürülmüş saklanır (Ders 0013)
        self.K[l][blk, :, ofs] = k
        self.V[l][blk, :, ofs] = v
        o = torch.empty_like(q)
        bas = 0
        for (dizi, n), son in zip(isler, kes):
            P = dizi.n_onb
            L = P + n
            tablo = dizi.tablo[:-(-L // B)]
            qs = q[bas:son]                       # (n, h, dh)
            if blok_dongusu and n == 1:
                o[bas] = paged_dikkat_blok(qs[0], self.K[l], self.V[l], tablo, L, B)
            else:
                Kg = self.K[l][tablo].permute(1, 0, 2, 3).reshape(self.G, -1, self.dh)[:, :L]
                Vg = self.V[l][tablo].permute(1, 0, 2, 3).reshape(self.G, -1, self.dh)[:, :L]
                maske = torch.arange(L, device=AYGIT)[None, :] <= (P + torch.arange(n, device=AYGIT))[:, None]
                og = F.scaled_dot_product_attention(qs.transpose(0, 1)[None], Kg[None], Vg[None], attn_mask=maske)
                o[bas:son] = og[0].transpose(0, 1)
            bas = son
        x = x + a.W_o(o.reshape(-1, self.h * self.dh))
        x = x + b.ffn(b.norm2(x))
    son_idx = torch.tensor([s - 1 for s in kes], device=AYGIT)
    logit = m.bas(m.son_norm(x[son_idx]))
    for dizi, n in isler:
        dizi.n_onb += n
        self.yon.kaydet(dizi)
    self.islenen += len(ids)
    return logit
