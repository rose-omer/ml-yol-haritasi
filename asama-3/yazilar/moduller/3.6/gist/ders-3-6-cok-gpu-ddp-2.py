# Ders 29 (PyTorch): DDP eğitim iskeleti. Tek GPU, CPU ya da torchrun ile çok GPU'da aynı dosya çalışır.
# Çok GPU:  torchrun --standalone --nproc-per-node=2 ddp_iskelet.py
# Tek süreç: python ddp_iskelet.py
import contextlib
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


def kur():
    """Süreç grubunu kur; (dagitik, rank, yerel_rank, dunya, cihaz) döndür."""
    dagitik = "RANK" in os.environ and "WORLD_SIZE" in os.environ     # torchrun bunları ayarlar
    if not dagitik:
        cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 0, 1, cihaz
    rank = int(os.environ["RANK"])                    # küresel sıra no
    yerel = int(os.environ["LOCAL_RANK"])             # bu makinedeki sıra no = GPU numarası
    dunya = int(os.environ["WORLD_SIZE"])             # toplam süreç sayısı
    if torch.cuda.is_available():
        torch.cuda.set_device(yerel)                  # bu süreç yalnız kendi GPU'sunu kullansın
        cihaz = torch.device("cuda", yerel)
        backend = "nccl"                              # GPU için önerilen arka uç
    else:
        cihaz = torch.device("cpu")
        backend = "gloo"                              # CPU (ve Windows) için
    dist.init_process_group(backend=backend)          # RANK, WORLD_SIZE, MASTER_* ortam değişkenlerini okur
    return True, rank, yerel, dunya, cihaz


def toplam_ortalama(deger_toplami, adet, cihaz, dagitik):
    """Ölçümleri süreçler arasında doğru ortalamaya çevir: toplam / toplam adet."""
    t = torch.tensor([deger_toplami, adet], dtype=torch.float64, device=cihaz)
    if dagitik:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)      # her süreç aynı toplamı alır
    return (t[0] / t[1]).item()


def main():
    dagitik, rank, yerel, dunya, cihaz = kur()
    ana = rank == 0                                   # yazdırma ve kaydetme yalnız rank 0'da
    torch.manual_seed(0)                              # aynı başlangıç ağırlıkları (DDP zaten rank 0'dan yayınlar)

    # --- Yapay veri ---
    X = torch.randn(1000, 20)
    y = (X[:, 0] + X[:, 1] > 0).long()
    veri = TensorDataset(X, y)
    ornekleyici = DistributedSampler(veri, shuffle=True, drop_last=True) if dagitik else None
    yukleyici = DataLoader(veri, batch_size=32,       # batch_size SÜREÇ BAŞINA: etkin batch = 32 * dunya * biriktirme
                           shuffle=ornekleyici is None, sampler=ornekleyici, drop_last=True)

    # --- Model ---
    model = nn.Sequential(nn.Linear(20, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 2))
    if dagitik and cihaz.type == "cuda":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)   # DDP'den ÖNCE dönüştür (yalnız GPU'da)
    model = model.to(cihaz)
    if dagitik:
        model = DDP(model, device_ids=[yerel] if cihaz.type == "cuda" else None)

    biriktirme = 2                                    # gradyan biriktirme adımı
    temel_lr = 1e-3                                   # süreç başına tek 32'lik batch için seçilmiş oran (varsayım)
    lr = temel_lr * dunya * biriktirme                # doğrusal ölçekleme: etkin batch = 32 * dunya * biriktirme (kaba başlangıç; warmup ile birlikte kullan)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    kayip_fn = nn.CrossEntropyLoss()

    for epoch in range(3):
        if ornekleyici is not None:
            ornekleyici.set_epoch(epoch)              # her epoch'ta farklı karıştırma; yoksa hep aynı sıra
        model.train()
        toplam_kayip, adet = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (xb, yb) in enumerate(yukleyici):
            xb, yb = xb.to(cihaz, non_blocking=True), yb.to(cihaz, non_blocking=True)
            son_mikro = (i + 1) % biriktirme == 0
            # son mikro-batch dışında gradyan eşitlemesini kapat: all-reduce yalnız etkin adımda çalışır
            baglam = model.no_sync() if (dagitik and not son_mikro) else contextlib.nullcontext()
            with baglam:
                kayip = kayip_fn(model(xb), yb)
                (kayip / biriktirme).backward()       # mikro-batch ortalamalarının ortalaması = büyük batch ortalaması
            toplam_kayip += kayip.item() * len(yb)    # ölçüm için gerçek (bölünmemiş) kayıp
            adet += len(yb)
            if son_mikro:                                 # etkin adım; batch sayısı biriktirmeye bölünmezse artan mikro-batch epoch sonunda atılır
                opt.step()
                opt.zero_grad(set_to_none=True)
        ort = toplam_ortalama(toplam_kayip, adet, cihaz, dagitik)   # tüm süreçlerin ortak ortalaması
        if ana:
            print(f"epoch {epoch} kayıp {ort:.4f} (dünya {dunya}, etkin batch {32 * dunya * biriktirme})")

    # --- Kaydet: yalnız rank 0; DDP sarmalayıcısını atmak için .module ---
    if ana:
        durum = model.module.state_dict() if dagitik else model.state_dict()
        torch.save(durum, "kontrol_noktasi.pt")
    if dagitik:
        dist.barrier()                                # kaydetme bitmeden öbür süreçler ilerlemesin
        dist.destroy_process_group()                  # temiz kapanış


if __name__ == "__main__":
    main()
