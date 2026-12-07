class AcisalBas(nn.Module):
    """Normalize softmax, CosFace ve ArcFace başlığı (ArcFace §3.1 denklem 2, 3, 4).
    hedef logit: softmax cos(t); cosface cos(t) - m; arcface cos(t + m). Bütün logitler s ile çarpılır."""

    def __init__(self, d, sinif, s, m, tur):
        super().__init__()
        self.W = nn.Parameter(torch.randn(sinif, d))
        self.s, self.m, self.tur = s, m, tur

    def forward(self, e, y):
        cos = (e @ F.normalize(self.W, dim=1).T).clamp(-1 + 1e-7, 1 - 1e-7)
        if self.tur == "cosface":
            hedef = cos - self.m
        elif self.tur == "arcface":
            phi = torch.cos(torch.acos(cos) + self.m)
            th, mm = math.cos(math.pi - self.m), math.sin(math.pi - self.m) * self.m
            hedef = torch.where(cos > th, phi, cos - mm)      # t + m > pi ise cos(t+m) artan olur: doğrusal sürüm
        else:
            hedef = cos
        bir_sicak = F.one_hot(y, cos.shape[1]).bool()
        return F.cross_entropy(self.s * torch.where(bir_sicak, hedef, cos), y)
