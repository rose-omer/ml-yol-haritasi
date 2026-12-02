import torch
from torch.utils.data import random_split

# n örnekli bir Dataset (veri) için 70/15/15 bölme; tohum sabit ki bölme tekrarlanabilir olsun
n = len(veri)
n_egit, n_dog = int(0.70 * n), int(0.15 * n)
n_test = n - n_egit - n_dog
g = torch.Generator().manual_seed(0)
egit, dogrulama, test = random_split(veri, [n_egit, n_dog, n_test], generator=g)

# Dikkat: aynı hastanın / videonun örnekleri varsa önce HASTAYA göre böl, sonra örneklere dağıt.
# Normalizasyon ortalaması/std'si YALNIZ egit kümesinden hesaplanır; dogrulama ve test'e bu değerler uygulanır.
