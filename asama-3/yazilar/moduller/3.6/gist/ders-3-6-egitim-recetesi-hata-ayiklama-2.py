# Ders 26 (PyTorch): tek batch testi + gradyan normu, güncelleme/ağırlık oranı ve ölü birim izleme
import math
import torch
from torch import nn


class Izleyici:
    """Forward hook ile ReLU çıktılarında ölü birim oranını, adım başına güncelleme/ağırlık oranını ölçer."""

    def __init__(self, model):
        self.model = model
        self.olu_oran = {}                                   # katman adı -> ölü birim oranı
        self.hist = {}                                       # katman adı -> aktivasyon histogramı (8 kutu)
        self.tutamaklar = []                                 # hook'ları sonra silmek için
        for ad, modul in model.named_modules():
            if isinstance(modul, nn.ReLU):                   # yalnız ReLU çıktılarına bak
                self.tutamaklar.append(modul.register_forward_hook(self._hook(ad)))

    def _hook(self, ad):
        def hook(modul, girdi, cikti):                       # forward hook imzası: (modül, girdiler, çıktı)
            with torch.no_grad():
                # eksen 0 batch: batch boyunca hiç ateşlenmeyen birim = ölü
                aktif = (cikti > 0).flatten(2).any(dim=2).any(dim=0) if cikti.dim() > 2 \
                    else (cikti > 0).any(dim=0)
                self.olu_oran[ad] = 1.0 - aktif.float().mean().item()
                self.hist[ad] = torch.histc(cikti.float().flatten(), bins=8).tolist()   # min-maks aralığını 8 kutuya böl
        return hook

    def gradyan_normu(self):
        # max_norm=inf: kırpma yapmaz, yalnız toplam normu döndürür
        return torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float("inf")).item()

    def adim_oncesi(self):
        # güncellemeden önce ağırlıkların kopyasını al
        self.eski = {ad: p.detach().clone() for ad, p in self.model.named_parameters() if p.dim() > 1}

    def guncelleme_orani(self):
        # optimizer.step()'ten sonra çağır: ||delta w|| / ||w||, katman başına
        oran = {}
        for ad, p in self.model.named_parameters():
            if ad in self.eski:
                fark = (p.detach() - self.eski[ad]).norm()
                oran[ad] = (fark / p.detach().norm()).item()
        return oran

    def kapat(self):
        for t in self.tutamaklar:
            t.remove()


def tek_batch_testi(model, x, y, kayip_fn, adim=300, lr=1e-3):
    """Tek batch'e ezberletme: kayıp ~0'a inmiyorsa hat bozuktur (kod, veri ya da model)."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    iz = Izleyici(model)
    for i in range(1, adim + 1):
        opt.zero_grad(set_to_none=True)                      # eski gradyanı temizle
        kayip = kayip_fn(model(x), y)                        # ileri geçiş + kayıp
        kayip.backward()                                     # geri geçiş
        gn = iz.gradyan_normu()                              # kırpmadan normu oku
        iz.adim_oncesi()                                     # ağırlık kopyası
        opt.step()                                           # güncelle
        if i in (1, 10, 50, 100, adim):
            oran = {k: round(math.log10(v + 1e-12), 2) for k, v in iz.guncelleme_orani().items()}
            print(f"adım {i:4d} kayıp {kayip.item():.4f} grad_norm {gn:.3f} log10(güncelleme/ağırlık) {oran} ölü {iz.olu_oran}")
    print("son aktivasyon histogramları:", iz.hist)
    iz.kapat()
    return kayip.item()


if __name__ == "__main__":
    torch.manual_seed(0)
    C = 5
    model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, C))
    x = torch.randn(16, 20)
    y = torch.randint(0, C, (16,))
    kayip_fn = nn.CrossEntropyLoss()                         # logit alır; softmax'ı içinde uygular

    with torch.no_grad():                                    # başlangıç kaybı: log C civarı mı?
        print("ilk kayıp:", kayip_fn(model(x), y).item(), "| log C:", math.log(C))
    son = tek_batch_testi(model, x, y, kayip_fn)
    print("son kayıp:", son)                                 # ~0 beklenir
