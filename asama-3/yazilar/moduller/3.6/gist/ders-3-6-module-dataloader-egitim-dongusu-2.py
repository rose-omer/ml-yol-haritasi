import torch
from torch.utils.data import DataLoader, TensorDataset
torch.manual_seed(0)
ds = TensorDataset(torch.randn(256, 2), torch.randint(0, 2, (256,)))
for pin in (False, True):
    dl = DataLoader(ds, batch_size=64, shuffle=False, pin_memory=pin)
    xb, yb = next(iter(dl))
    print(f"pin_memory={pin}: xb.is_pinned()={xb.is_pinned()}  yb.is_pinned()={yb.is_pinned()}")
xg = xb.to("cuda", non_blocking=True)
torch.cuda.synchronize()
print("GPU'ya kopya:", xg.device, "| değerler eşit:", torch.equal(xg.cpu(), xb))
