class RMSNorm(nn.Module):
    """RMSNorm (Zhang ve Sennrich 2019), öğrenilen ölçek: x / sqrt(mean(x^2) + eps) * w; son eksende."""

    def __init__(self, dh, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dh))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class Akim(nn.Module):
    """Bir modalitenin (görüntü ya da metin) kendi ağırlıkları: LN, modülasyon (6 d), qkv, çıkış, MLP, isteğe bağlı QK-RMSNorm."""

    def __init__(self, d, bas, qk_norm):
        super().__init__()
        self.bas = bas
        self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.qkv = nn.Linear(d, 3 * d)
        self.cik = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.qn = RMSNorm(d // bas) if qk_norm else nn.Identity()
        self.kn = RMSNorm(d // bas) if qk_norm else nn.Identity()

    def qkv_ayir(self, h):
        B, T, d = h.shape
        q, k, v = self.qkv(h).reshape(B, T, 3, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)    # (B, bas, T, dh)
        return self.qn(q), self.kn(k), v


class MMBlok(nn.Module):
    """SD3 Şekil 2b: iki akış, ayrı ağırlık; q, k, v dizi ekseninde birleştirilir, tek dikkat; çıktı ayrılır."""

    def __init__(self, d, bas, qk_norm=True):
        super().__init__()
        self.bas = bas
        self.x = Akim(d, bas, qk_norm)          # görüntü akışı
        self.m = Akim(d, bas, qk_norm)          # metin akışı
        self.kaydet = False
        self.son_agirlik = None

    def forward(self, x, m, c):
        """x: (B, T, d) görüntü; m: (B, L, d) metin; c: (B, d) = t gömmesi + havuzlanmış metin. Sıra: [metin, görüntü]."""
        B, T, d = x.shape
        L = m.shape[1]
        kx1, sx1, gx1, kx2, sx2, gx2 = self.x.mod(c).chunk(6, dim=1)
        km1, sm1, gm1, km2, sm2, gm2 = self.m.mod(c).chunk(6, dim=1)
        qx, kx, vx = self.x.qkv_ayir(modulate(self.x.n1(x), kx1, sx1))
        qm, km, vm = self.m.qkv_ayir(modulate(self.m.n1(m), km1, sm1))
        q, k, v = (torch.cat([a, b], dim=2) for a, b in ((qm, qx), (km, kx), (vm, vx)))      # (B, bas, L+T, dh)
        if self.kaydet:
            self.son_agirlik = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1).detach()
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L + T, d)
        om, ox = o[:, :L], o[:, L:]
        x = x + gx1[:, None] * self.x.cik(ox)
        m = m + gm1[:, None] * self.m.cik(om)
        x = x + gx2[:, None] * self.x.mlp(modulate(self.x.n2(x), kx2, sx2))
        m = m + gm2[:, None] * self.m.mlp(modulate(self.m.n2(m), km2, sm2))
        return x, m


class MMDiT(nn.Module):
    """Küçük MMDiT: görüntü akışı = yama gömmesi + sin-cos konum; metin akışı = sözcük gömmesi + öğrenilen konum;
    c = t gömmesi + havuzlanmış metin (SD3 Şekil 2a'daki c_vec rolü). Son katman yalnız görüntü tokenlarını çözer."""

    def __init__(self, d=64, derinlik=4, bas=4, qk_norm=True, I=I_GIZIL, C=C_GIZIL, p=1):
        super().__init__()
        assert d % 4 == 0 and d % bas == 0
        self.I, self.C, self.p = I, C, p
        self.yama = nn.Linear(p * p * C, d)
        self.register_buffer("pos", torch.tensor(sincos_2d(d, I // p), dtype=torch.float32)[None])
        self.kelime = nn.Embedding(KELIME, d)
        self.mpos = nn.Parameter(torch.zeros(1, L_METIN, d))
        self.t_gom = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.havuz = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.bloklar = nn.ModuleList([MMBlok(d, bas, qk_norm) for _ in range(derinlik)])
        self.son = SonKatman(d, p, C, True)
        self.baslat()

    def baslat(self):
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.normal_(self.kelime.weight, std=0.02)
        nn.init.normal_(self.mpos, std=0.02)
        for b in self.bloklar:                         # adaLN-Zero: iki akışta da kapılar (2. ve 5. dilim) sıfır
            for ak in (b.x, b.m):
                d = ak.mod[1].weight.shape[1]
                for a in (2, 5):
                    nn.init.zeros_(ak.mod[1].weight[a * d:(a + 1) * d])
                    nn.init.zeros_(ak.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.son.lin.weight)
        nn.init.zeros_(self.son.lin.bias)

    def forward(self, z, t, yazi):
        """z: (B, C, I, I); t in [0, 1] (t = 1 gürültü); yazi: (B, L) tamsayı tokenlar (BOS = boş)."""
        x = self.yama(yamala(z, self.p)) + self.pos
        m = self.kelime(yazi) + self.mpos
        c = self.t_gom(d9.zaman_gommesi(1000.0 * t, 256)) + self.havuz(m.mean(1))
        T = x.shape[1]
        for b in self.bloklar:
            x, m = b(x, m, c)
        return yama_geri(self.son(x[:, :T], c), self.p, self.C)
