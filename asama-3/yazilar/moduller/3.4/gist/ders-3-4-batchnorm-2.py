import torch
import torch.nn as nn

# Linear + BatchNorm1d: sapma gereksiz, bias=False yazılır
model = nn.Sequential(
    nn.Linear(64, 128, bias=False),
    nn.BatchNorm1d(128),        # momentum=0.1, eps=1e-5 varsayılan
    nn.ReLU(),
    nn.Linear(128, 10),
)
# Evrişim: BatchNorm2d, kanal sayısı C verilir
blok = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU())

model.train()                   # istatistik batch'ten, hareketli ortalama güncellenir
# ... eğitim döngüsü ...
model.eval()                    # istatistik kayıtlı r_mu, r_var; güncelleme yok
with torch.no_grad():
    cikis = model(torch.randn(1, 64))   # tek örnek: yalnız eval modunda geçerli
