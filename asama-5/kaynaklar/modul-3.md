# Aşama 5, Modül 3 — kaynak notu (Ders 0008-0010)
Ortak: `ortak.md`. Kaynak: UDL Böl. 12 (§12.10 görüntü transformer'ları); Attention (1706.03762 §3.2.1 (1) ölçekli iç çarpım, §3.2.2 çok başlı); ViT (2010.11929 §3.1 (1)-(4), Tablo 1 model boyları); Swin (2103.14030 §3.2 pencere dikkati ve karmaşıklık (1)-(2), kaydırılmış pencere ve döngüsel kaydırma maskesi, göreli konum yanlılığı (4)); Grad-CAM (1610.02391 §3 (1)-(2)); saliency (1312.6034).
## Dikkat
- `torch.nn.functional.scaled_dot_product_attention` ile sıfırdan dikkat sayısal karşılaştırılır (float32, tolerans yazılır).
- timm model adları: `vit_tiny_patch16_224`, `vit_small_patch16_224`, `swin_tiny_patch4_window7_224`, `convnext_tiny`, `resnet50`; ağırlık indirme timm/HF resmî depodan.
- Grad-CAM: \(\alpha_k^c = \frac1Z\sum_{i,j}\partial y^c/\partial A^k_{ij}\), \(L^c = \mathrm{ReLU}(\sum_k \alpha_k^c A^k)\). Karşılaştırma paketi `grad-cam` (pip adı), içe aktarma `pytorch_grad_cam`.
- Bütünleşik gradyanlar (Sundararajan 2017) ve dikkat yayılımı (Abnar, Zuidema 2020) makaleleri indirilmedi; formüller derste türetilir, adla anılır.
- Ağırlık rastgeleleştirme denetimi: Adebayo ve ark. 2018 ("Sanity Checks for Saliency Maps") adla anılır.
