# Ders 27 (PyTorch): AMP eğitim döngüsü; float16 + GradScaler ya da bfloat16 (ölçeksiz)
import torch
from torch import nn

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
cuda_var = cihaz == "cuda"

# Hangi duyarlık? bfloat16 desteği varsa ölçekleme gerekmez; yoksa float16 + GradScaler
bf16 = cuda_var and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if bf16 else torch.float16
olcekleme = cuda_var and not bf16                     # yalnız float16'da GradScaler aç

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(cihaz)   # ağırlıklar float32 kalır
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
kayip_fn = nn.CrossEntropyLoss()
olcekleyici = torch.amp.GradScaler(cihaz, enabled=olcekleme)   # enabled=False ise çağrılar işlem yapmaz

x = torch.randn(256, 64, device=cihaz)
y = torch.randint(0, 10, (256,), device=cihaz)

for adim in range(1, 101):
    opt.zero_grad(set_to_none=True)
    # autocast yalnız ileri geçişi ve kaybı sarar; backward dışarıda
    with torch.autocast(device_type=cihaz, dtype=amp_dtype, enabled=cuda_var):
        cikti = model(x)                              # Linear: float16/bfloat16'da çalışır
        kayip = kayip_fn(cikti, y)                    # cross_entropy: autocast float32'ye çıkarır
    olcekleyici.scale(kayip).backward()               # 1) kaybı ölçekle, 2) geri yay (gradyanlar ölçekli)
    olcekleyici.unscale_(opt)                         # 3) gradyanları gerçek ölçeğe döndür (float32 parametreler üzerinde)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # kırpma, ölçek geri alındıktan sonra
    olcekleyici.step(opt)                             # 4) inf/NaN varsa opt.step() atlanır
    olcekleyici.update()                              # 5) ölçeği güncelle (inf: yarıya; uzun süre sorunsuz: ikiye)
    if adim % 25 == 0:
        olcek = olcekleyici.get_scale() if olcekleme else 1.0
        print(f"adım {adim:3d} kayıp {kayip.item():.4f} grad_norm {gn.item():.3f} ölçek {olcek}")

# Çıkarım: autocast yeterli, GradScaler gerekmez
model.eval()
with torch.no_grad(), torch.autocast(device_type=cihaz, dtype=amp_dtype, enabled=cuda_var):
    dogruluk = (model(x).argmax(dim=1) == y).float().mean().item()
print("doğruluk:", dogruluk)
