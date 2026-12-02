# Ders 30 (PyTorch): DataLoader işçi tohumu, üreteç ve deterministik mod
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def seed_worker(worker_id):
    # Her işçinin torch tohumu, ana üretecin base_seed'i + worker_id'dir; NumPy ve random'a elle aktar
    tohum = torch.initial_seed() % 2 ** 32       # NumPy tohumu 32 bite sığmalı
    np.random.seed(tohum)
    random.seed(tohum)


def yukleyici_olustur(veri, tohum, batch=16, isci=2):
    g = torch.Generator()                         # karıştırma ve base_seed için ayrı üreteç
    g.manual_seed(tohum)
    return DataLoader(veri, batch_size=batch, shuffle=True, num_workers=isci,
                      worker_init_fn=seed_worker, generator=g)   # Windows'ta isci>0 için if __name__ == "__main__" gerekir


if __name__ == "__main__":
    veri = TensorDataset(torch.arange(64).float().unsqueeze(1))
    a = [b[0].flatten().tolist() for b in yukleyici_olustur(veri, tohum=0)]   # birinci koşu
    b = [b[0].flatten().tolist() for b in yukleyici_olustur(veri, tohum=0)]   # aynı tohumla ikinci koşu
    print("aynı tohum, aynı sıra mı:", a == b)

    # Deterministik mod: deterministiği olmayan işlem varsa uyarı ver (warn_only=True) ya da hata ver (False)
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("deterministik mod açık mı:", torch.are_deterministic_algorithms_enabled())
