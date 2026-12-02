import os
import tempfile

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CALISAN = 0          # Windows'ta küçük bellek-içi veri için 0 en hızlısı; >0 ise aşağıdaki __main__ koruması şart
EPOCH = 12           # toplam epoch
KONTROL_EPOCH = 5    # bu epoch sonunda kontrol noktası yaz


# ---------------------- Dataset: tek örnek döndürür ----------------------
class NoktaVeri(Dataset):
    """3 sınıflı 2B Gauss kümeleri. Dosya düzeyinde tanımlı: spawn ile işçi süreçlerine aktarılabilir."""
    def __init__(self, n, tohum):
        g = torch.Generator().manual_seed(tohum)                       # bu veri kümesine özel rastgelelik
        merkez = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])   # üç sınıf merkezi
        self.y = torch.randint(0, 3, (n,), generator=g)                # int64 etiketler
        self.x = merkez[self.y] + 1.2 * torch.randn(n, 2, generator=g) # merkez + gürültü

    def __len__(self):                                                  # DataLoader'ın örnek sayısını bilmesi için
        return len(self.y)

    def __getitem__(self, i):                                           # i. örnek: (girdi, etiket)
        return self.x[i], self.y[i]


# ---------------------- Module: parametre, buffer, alt modül ----------------------
class MLP(nn.Module):
    def __init__(self, girdi=2, gizli=32, sinif=3, p=0.1):
        super().__init__()                                              # önce üst sınıfı kur: kayıt sözlükleri burada açılır
        self.govde = nn.Sequential(                                     # alt modül: __setattr__ onu _modules'e kaydeder
            nn.Linear(girdi, gizli), nn.BatchNorm1d(gizli), nn.ReLU(), nn.Dropout(p),
            nn.Linear(gizli, gizli), nn.ReLU())
        self.kafa = nn.Linear(gizli, sinif)
        self.register_buffer("ort", torch.zeros(girdi))                 # buffer: eğitilmez, state_dict'e girer, .to() ile taşınır
        self.register_buffer("std", torch.ones(girdi))

    def forward(self, x):
        x = (x - self.ort) / self.std                                   # girdi standardizasyonu (buffer'lardaki istatistikle)
        return self.kafa(self.govde(x))                                 # logit döndür (softmax kayıp içinde)


def eniyileyici_kur(model, lr=1e-2):
    var = [p for p in model.parameters() if p.ndim >= 2]                # ağırlık matrisleri: sönüm uygula
    yok = [p for p in model.parameters() if p.ndim < 2]                 # sapma ve BatchNorm parametreleri: sönüm yok
    opt = torch.optim.AdamW([{"params": var, "weight_decay": 1e-2},
                             {"params": yok, "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCH)   # epoch başına bir adım
    return opt, sched, sum(p.numel() for p in var), sum(p.numel() for p in yok)


# ---------------------- eğitim ve doğrulama döngüleri ----------------------
def egit_epoch(model, yukleyici, kayip_fn, opt, cihaz):
    model.train()                                                       # dropout açık, BatchNorm batch istatistiğiyle
    toplam, dogru, n = 0.0, 0, 0
    for xb, yb in yukleyici:
        xb = xb.to(cihaz, non_blocking=True)                            # pin_memory + non_blocking: GPU'ya eşzamansız kopya
        yb = yb.to(cihaz, non_blocking=True)
        opt.zero_grad(set_to_none=True)                                 # 1) eski gradyanı temizle
        z = model(xb)                                                   # 2) ileri geçiş (graf kurulur)
        kayip = kayip_fn(z, yb)                                         # 3) skaler kayıp
        kayip.backward()                                                # 4) geri geçiş: .grad dolar
        opt.step()                                                      # 5) parametreleri güncelle
        toplam += kayip.item() * len(yb)                                # batch ortalamasını batch boyutuyla ağırlıkla
        dogru += (z.argmax(1) == yb).sum().item()
        n += len(yb)
    return toplam / n, dogru / n                                        # epoch ortalaması: toplam / örnek sayısı


@torch.no_grad()                                                        # doğrulamada graf kurma
def dogrula(model, yukleyici, kayip_fn, cihaz):
    model.eval()                                                        # dropout kapalı, BatchNorm hareketli ortalamayla
    toplam, dogru, n = 0.0, 0, 0
    for xb, yb in yukleyici:
        xb, yb = xb.to(cihaz), yb.to(cihaz)
        z = model(xb)
        toplam += kayip_fn(z, yb).item() * len(yb)
        dogru += (z.argmax(1) == yb).sum().item()
        n += len(yb)
    return toplam / n, dogru / n


# ---------------------- kontrol noktası ----------------------
def kaydet(yol, model, opt, sched, epoch, en_iyi):
    gecici = yol + ".tmp"
    torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "en_iyi": en_iyi}, gecici)  # önce geçici dosyaya yaz
    os.replace(gecici, yol)                                             # sonra atomik taşı: yarım dosya kalmaz


def yukle(yol, model, opt, sched, cihaz):
    ck = torch.load(yol, map_location=cihaz, weights_only=True)         # yalnız tensör ve temel tür kabul eder
    model.load_state_dict(ck["model"])                                  # parametre + buffer'lar
    opt.load_state_dict(ck["opt"])                                      # Adam'ın m, v ve adım sayıları
    sched.load_state_dict(ck["sched"])                                  # çizelgenin kaçıncı adımda olduğu
    return ck["epoch"] + 1, ck["en_iyi"]                                # kaldığımız yerden: sonraki epoch


def calistir(model, opt, sched, egitim_y, dogrulama_y, kayip_fn, cihaz, bas, bit, yol, en_iyi=0.0):
    for e in range(bas, bit):
        lr = opt.param_groups[0]["lr"]                                  # bu epoch'ta kullanılacak oran
        tk, td = egit_epoch(model, egitim_y, kayip_fn, opt, cihaz)
        vk, vd = dogrula(model, dogrulama_y, kayip_fn, cihaz)
        sched.step()                                                    # opt.step()'ten SONRA, epoch sonunda
        en_iyi = max(en_iyi, vd)
        print(f"epoch {e+1:2d}/{EPOCH}  lr {lr:.6f}  eğitim {tk:.4f}/{td:.3f}  doğrulama {vk:.4f}/{vd:.3f}")
        if e == KONTROL_EPOCH:
            kaydet(yol, model, opt, sched, e, en_iyi)
            print(f"kontrol noktası yazıldı: epoch {e}")
    return en_iyi


def main():
    torch.manual_seed(0)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    egitim_v, dogrulama_v = NoktaVeri(1000, tohum=0), NoktaVeri(300, tohum=1)
    pin = cihaz == "cuda"                                               # pin_memory yalnız GPU'ya kopyayı hızlandırır
    egitim_y = DataLoader(egitim_v, batch_size=64, shuffle=True, drop_last=True, num_workers=CALISAN,
                          pin_memory=pin, generator=torch.Generator().manual_seed(0))
    dogrulama_y = DataLoader(dogrulama_v, batch_size=256, shuffle=False)
    print("eğitim batch sayısı:", len(egitim_y), " doğrulama batch sayısı:", len(dogrulama_y))
    xb, yb = next(iter(egitim_y))
    print("batch şekilleri:", tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype)

    model = MLP().to(cihaz)
    model.ort.copy_(egitim_v.x.mean(0))                                 # buffer'a eğitim istatistiğini yaz (yerinde, graf dışı)
    model.std.copy_(egitim_v.x.std(0))
    print("parametre sayısı:", sum(p.numel() for p in model.parameters()))
    print("tampon adları:", [n for n, _ in model.named_buffers()])
    print("state_dict anahtar sayısı:", len(model.state_dict()))

    opt, sched, n_var, n_yok = eniyileyici_kur(model)
    print("sönümlü:", n_var, " sönümsüz:", n_yok)
    kayip_fn = nn.CrossEntropyLoss()

    # train()/eval() farkı: aynı girdiyle iki çıktı
    m2 = MLP()
    girdi = torch.randn(8, 2)
    m2.train(); a1, a2 = m2(girdi), m2(girdi)
    print("train kipi: iki çıktı aynı mı:", torch.equal(a1, a2), " num_batches_tracked:", int(m2.govde[1].num_batches_tracked))
    m2.eval(); b1, b2 = m2(girdi), m2(girdi)
    print("eval kipi : iki çıktı aynı mı:", torch.equal(b1, b2), " num_batches_tracked:", int(m2.govde[1].num_batches_tracked))

    yol = os.path.join(tempfile.gettempdir(), "kontrol.pt")
    calistir(model, opt, sched, egitim_y, dogrulama_y, kayip_fn, cihaz, 0, EPOCH, yol)

    # kontrol noktasından devam: taze nesneler kur, durumu yükle, kalan epoch'ları çalıştır
    print("--- kontrol noktasından devam ---")
    model2 = MLP().to(cihaz)
    opt2, sched2, _, _ = eniyileyici_kur(model2)
    bas, en_iyi = yukle(yol, model2, opt2, sched2, cihaz)               # en iyi doğrulama değeri de kayıttan gelir
    print("sonraki epoch:", bas, " lr:", f"{opt2.param_groups[0]['lr']:.6f}",
          " eniyileyici durumu yüklü parametre sayısı:", len(opt2.state_dict()["state"]))
    calistir(model2, opt2, sched2, egitim_y, dogrulama_y, kayip_fn, cihaz, bas, EPOCH, yol, en_iyi)
    os.remove(yol)


if __name__ == "__main__":      # Windows'ta num_workers > 0 iken zorunlu: spawn işçileri bu dosyayı yeniden içe aktarır
    main()
