import torch
from torchvision.ops import StochasticDepth

torch.manual_seed(0)
z = torch.ones(10000, 1, 1, 1)
sd = StochasticDepth(0.3, mode="row"); sd.train()
o = sd(z)
print("tutulan oran", round((o != 0).float().mean().item(), 4), "tutulanın değeri", o[o != 0].unique().tolist(), "ortalama", round(o.mean().item(), 4))
sd.eval(); print("eval kimlik:", torch.equal(sd(z), z))
zb = torch.ones(8, 1, 1, 1)
print("row  :", StochasticDepth(0.5, mode="row")(zb).flatten().tolist())
print("batch:", StochasticDepth(0.5, mode="batch")(zb).flatten().tolist())
print(sd)
