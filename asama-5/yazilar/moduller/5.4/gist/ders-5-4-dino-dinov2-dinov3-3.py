import math, torch, torch.nn.functional as F
def koleo(aci):
    a = torch.tensor(aci).double() * math.pi / 180
    X = F.normalize(torch.stack([a.cos(), a.sin()], 1), dim=-1)
    D = torch.cdist(X, X) + torch.diag(torch.full((len(X),), float("inf")).double())
    return -D.min(1).values.log().mean().item()
print([round(koleo(a), 4) for a in ([0, 90, 180, 270], [0, 90, 180, 200], [0, 10, 180, 190])])
# [-0.3466, 0.3555, 1.7469]
