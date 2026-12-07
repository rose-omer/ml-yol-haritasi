class LoRALinear(nn.Module):
    """h = W0 x + b + s (alpha/r) B (A x); W0 donuk; A: (r, k) kaiming-uniform (a = sqrt 5), B: (d, r) sıfır."""

    def __init__(self, taban: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.taban = taban
        for q in self.taban.parameters():
            q.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.A = nn.Parameter(torch.empty(r, taban.in_features, dtype=taban.weight.dtype, device=taban.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(taban.out_features, r, dtype=taban.weight.dtype, device=taban.weight.device))
        self.s = 1.0                                    # çıkarımda karıştırma ölçeği (eğitimde 1)

    @property
    def olcek(self):
        return self.alpha / self.r

    def delta(self):
        return self.olcek * (self.B @ self.A)

    def forward(self, x):
        return self.taban(x) + self.s * self.olcek * F.linear(F.linear(x, self.A), self.B)


def lora_ekle(model, hedefler, r, alpha=None):
    """Adı 'bloklar.' ile başlayan ve hedeflerden biriyle biten her nn.Linear'ı LoRALinear ile değiştirir."""
    alpha = float(r if alpha is None else alpha)
    for ad, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and ad.startswith("bloklar.") and any(ad.endswith(h) for h in hedefler):
            ana, _, son = ad.rpartition(".")
            setattr(model.get_submodule(ana), son, LoRALinear(mod, r, alpha))
    return model
