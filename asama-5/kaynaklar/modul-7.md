# Aşama 5, Modül 7 — kaynak notu (Ders 0024-0027)

Ortak: `ortak.md`. Kaynak: FCN (1411.4038 §3-4), U-Net (1505.04597 §2), DeepLabv3+ (1802.02611 §3: atrous, ASPP, kodlayıcı-çözücü); Mask R-CNN (1703.06870 §3: maske başlığı, RoIAlign); Panoptic Segmentation (1801.00868 §4: PQ = SQ × RQ); Mask2Former (2112.01527 §3.2 maskeli dikkat); SAM (2304.02643 §3 model, §4 veri motoru), SAM 2 (2408.00714 §4 bellek mekanizması), SAM 3 (2511.16719: kavram istemi, varlık başlığı). Numaraları metinden doğrula.

## Dikkat
- mIoU: sınıf bazlı \(TP/(TP+FP+FN)\), karışıklık matrisinden. Dice kaybı \(1 - \frac{2\sum pg + \epsilon}{\sum p + \sum g + \epsilon}\).
- PQ eşleşmesi IoU > 0,5 (eşleşmenin benzersizliği 1801.00868'de teorem olarak verilir).
- `panopticapi` pip'te olmayabilir (GitHub cocodataset/panopticapi); kurulamazsa PQ sıfırdan yazılır ve elle küçük örnekte doğrulanır.
- Ağırlıklar: Mask2Former HF `facebook/mask2former-swin-tiny-coco-panoptic`; SAM 2 HF `facebook/sam2.1-hiera-tiny` (transformers ya da resmî `sam2` paketi); SAM 3 HF `facebook/sam3` erişim onayı isteyebilir → indirilemezse adım "bu makinede çalıştırılmadı" diye işaretlenir, raporda belirtilir.
- Video: `asama-4/veri/opencv/vtest.avi` (yayalar). Elle maske yerine ilk karede elle seçilmiş nokta istemi; kare başına IoU, ilk kare maskesinin optik akışla taşınmış hâline ya da SAM görüntü modu maskesine göre hesaplanır; yöntem derste açık yazılır.
