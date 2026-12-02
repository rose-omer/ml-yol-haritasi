import torch
from torch import nn

model = nn.Linear(10, 1)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
MAX_NORM = 1.0                                   # eşik: kırpmasız normların dağılımından seçilir
loss_fn = nn.MSELoss()

def egitim_adimi(x, y):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    if not torch.isfinite(loss):                 # NaN ayıklama adım 1: ilk sonlu olmayan kaybı yakala
        print("kayıp sonlu değil, batch atlandı"); return None
    loss.backward()
    # AMP kullanılıyorsa burada: scaler.unscale_(opt)  (Ders 27)
    toplam_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)   # KIRPMADAN ÖNCEKİ normu döndürür
    if not torch.isfinite(toplam_norm):          # NaN/inf gradyan: kırpma düzeltmez, adımı at
        opt.zero_grad(set_to_none=True); print("norm sonlu değil, adım atlandı"); return None
    opt.step()
    return float(loss), float(toplam_norm)       # normu günlüğe yaz; kırpılan adım oranını hesapla

# Değere göre kırpma (yön değişir):
#   torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)
# Eşdeğer elle yazım (küresel norm):
#   norm = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None))
#   katsayi = torch.clamp(MAX_NORM / (norm + 1e-6), max=1.0)
#   for p in model.parameters():
#       if p.grad is not None: p.grad.mul_(katsayi)
