# Aşama 5, Modül 2 — kaynak notu (Ders 0004-0007)
Ortak: `ortak.md`. Kaynak: UDL Böl. 10-11; ResNet (1512.03385: §3.3 mimari, Tablo 1; darboğaz §4.1), ResNet-D (1812.01187 §4.1, Şekil 2), ResNeXt (1611.05431 §3), MobileNetV2 (1801.04381 §3: ters artık, doğrusal darboğaz), MobileNetV3 (1905.02244 §5: h-swish, SE), EfficientNet (1905.11946 §3.3 bileşik ölçekleme (3): \(\alpha\beta^2\gamma^2 \approx 2\)), ConvNeXt (2201.03545 §2 adım adım "modernizasyon" ve Şekil 2). LeNet/AlexNet/VGG: UDL ve D2L.
## Dikkat
- Parametre sayıları kodla `torchvision.models` / `timm` modellerinden ölçülür; makaledeki yuvarlanmış sayılarla birlikte yazılır.
- Gecikme ölçümü: ısınma, `torch.cuda.synchronize()`, ≥ 50 tekrar, medyan; GPU ölçümü `gpu_calistir.py` ile. Batch 1 ve 224×224.
- CIFAR-10 eğitimleri: alt küme (ör. 10 bin örnek), ≤ 10 epoch, AMP; süre ve doğruluk derste.
- ConvNeXt LayerNorm: `channels_last` (N,H,W,C) üzerinde `nn.LayerNorm(C)` ile `channels_first` özel uygulamasının eşitliği sayısal denetlenir.
