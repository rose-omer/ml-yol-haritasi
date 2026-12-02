import torch

istat = {}
def kanca(ad):
    def f(modul, girdi, cikti):
        istat[ad] = dict(ort=cikti.mean().item(), std=cikti.std().item(),
                         sifir=(cikti == 0).float().mean().item())
    return f

for ad, m in model.named_modules():
    if isinstance(m, (torch.nn.ReLU, torch.nn.Tanh)):
        m.register_forward_hook(kanca(ad))           # ileri geçişte aktivasyon istatistiği

loss = torch.nn.functional.cross_entropy(model(x), y)   # ileri geçiş: kancalar burada çalışır
loss.backward()
for ad, p in model.named_parameters():
    if p.grad is not None:
        print(ad, "grad normu:", p.grad.norm().item(),
              "grad/ağırlık:", (p.grad.norm() / p.norm()).item())
