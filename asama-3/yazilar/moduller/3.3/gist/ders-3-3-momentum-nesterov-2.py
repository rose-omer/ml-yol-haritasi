import torch

th = torch.nn.Parameter(torch.tensor([1.0, 0.3]))   # parametre
lam = torch.tensor([1.0, 100.0])                     # yüzeyin özdeğerleri
opt = torch.optim.SGD([th], lr=0.005, momentum=0.9, nesterov=True)  # A biçimi + Nesterov

for _ in range(100):
    opt.zero_grad()                                  # gradyanı sıfırla (Ders 24)
    loss = 0.5 * (lam * th ** 2).sum()               # L = 1/2 sum(lam_i th_i^2)
    loss.backward()                                  # gradyanı hesapla
    opt.step()                                       # buf = 0.9*buf + g; th -= lr*(g + 0.9*buf)

print(th.detach().numpy())
