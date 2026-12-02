import torch
model = torch.nn.Linear(10, 1)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
T, Tw = 1000, 100
# LambdaLR: lr = temel_lr * f(adım). Burada f, warmup + kosinüs çarpanıdır.
import math
def f(t):
    if t < Tw:
        return (t + 1) / Tw
    return 0.5 * (1 + math.cos(math.pi * (t - Tw) / (T - Tw)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=f)
for t in range(T):
    # ... ileri geçiş, kayıp, geri geçiş ...
    opt.step()      # önce eniyileyici adımı
    sched.step()    # sonra çizelge adımı
