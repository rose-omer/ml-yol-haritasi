# Aşama 5, Modül 1 — kaynak notu (Ders 0001-0003)
Ortak kaynaklar, GPU kuralı ve ortam: `ortak.md`. Kaynak: UDL Böl. 10; D2L "Convolutional Neural Networks" bölümleri; PyTorch belgesi `torch.nn.Conv2d`, `MaxPool2d`, `torch.nn.functional.conv2d`, `torch.utils.flop_counter.FlopCounterMode`.
## Dikkat
- Çıkış boyu (PyTorch Conv2d belgesi): \(H_{out} = \lfloor (H + 2p - d(k-1) - 1)/s \rfloor + 1\).
- Alıcı alan yinelemesi: \(j_l = j_{l-1}s_l\), \(r_l = r_{l-1} + (k_l - 1)d_l\,j_{l-1}\) (\(r_0 = 1, j_0 = 1\)).
- Derinlik ayrık maliyet oranı: \(\frac{1}{C_{out}} + \frac{1}{k^2}\) (MobileNet; 1801.04381 §3.1).
- PyTorch `conv2d` çapraz korelasyondur. Geri geçiş: \(\partial L/\partial X\) = \(\partial L/\partial Y\)'nin çevrilmiş çekirdekle tam (full) konvolüsyonu (adımlıda araya sıfır ekleme); \(\partial L/\partial W\) = \(X\) ile \(\partial L/\partial Y\) korelasyonu.
- MAC/FLOP: `FlopCounterMode` FLOP sayar (1 MAC = 2 FLOP); derste birim açık yazılır. `torchinfo` gerekirse kurulur.
- Bu modül GPU gerektirmez; CPU ile çalıştır.
