# Aşama 5 — ortak kaynaklar ve kurallar

Araştırma: 2026-12-01. Metinler `asama-5/kaynaklar/metin/` altında (git'e girmez; dosya adı arXiv numarasıdır, "=== SAYFA n ===" PDF sayfasıdır).

## Kitaplar
| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| UDL | Prince. Understanding Deep Learning (MIT Press 2023; PDF sürümü 2026-09-02) | https://udlbook.github.io/udlbook/ | udl.txt |
| D2L | Zhang, Lipton, Li, Smola. Dive into Deep Learning (çevrim içi PDF, güncel sürüm) | https://d2l.ai | d2l.txt |

UDL: Böl. 10 evrişim ağları, Böl. 11 artık ağlar, Böl. 12 transformer'lar (§12.10 görüntü transformer'ları), Böl. 14 denetimsiz öğrenme. D2L PDF'in bölüm numaraları web sürümünden farklıdır; metinde arayıp kullan.

## Makaleler (metin dosyası = arXiv numarası)
| Ders | Makale | arXiv |
|---|---|---|
| 0002, 0006 | MobileNetV2 / MobileNetV3 / EfficientNet / SqueezeNet | 1801.04381 / 1905.02244 / 1905.11946 / 1602.07360 |
| 0005 | ResNet; Bag of Tricks (ResNet-D); ResNeXt | 1512.03385; 1812.01187; 1611.05431 |
| 0007 | ConvNeXt | 2201.03545 |
| 0008 | Attention Is All You Need; ViT | 1706.03762; 2010.11929 |
| 0009 | Swin | 2103.14030 |
| 0010 | Grad-CAM; Saliency (Simonyan) | 1610.02391; 1312.6034 |
| 0011 | SimCLR; MoCo | 2002.05709; 1911.05722 |
| 0012 | MAE | 2111.06377 |
| 0013 | DINO; DINOv2; DINOv3 | 2104.14294; 2304.07193; 2508.10104 |
| 0015 | Faster R-CNN; FPN | 1506.01497; 1612.03144 |
| 0016 | YOLO; YOLOv3; YOLOv7 | 1506.02640; 1804.02767; 2207.02696 |
| 0017 | Focal loss; Class-balanced loss | 1708.02002; 1901.05555 |
| 0019 | DETR; Deformable DETR | 2005.12872; 2010.04159 |
| 0020 | RT-DETR; D-FINE; RF-DETR | 2304.08069; 2410.13842; 2511.09554 |
| 0022 | CLIP; SigLIP | 2103.00020; 2303.15343 |
| 0023 | Grounding DINO; OWLv2; YOLO-World | 2303.05499; 2306.09683; 2401.17270 |
| 0024 | FCN; U-Net; DeepLabv3+ | 1411.4038; 1505.04597; 1802.02611 |
| 0025 | Mask R-CNN; Panoptic Segmentation | 1703.06870; 1801.00868 |
| 0026 | Mask2Former | 2112.01527 |
| 0027 | SAM; SAM 2; SAM 3 | 2304.02643; 2408.00714; 2511.16719 |
| 0029 | SORT; HOTA | 1602.00763; 2009.07736 |
| 0030 | FaceNet (üçlü kayıp); ArcFace | 1503.03832; 1801.07698 |
| 0031 | ReID Bag of Tricks | 1903.07071 |
| 0032 | DeepSORT; ByteTrack | 1703.07402; 2110.06864 |
| 0033 | BoT-SORT; OC-SORT | 2206.14651; 2203.14360 |
| 0035 | VideoMAE; V-JEPA 2 | 2203.12602; 2506.09985 |
| 0036 | ViTPose; RTMPose | 2204.12484; 2303.07399 |
| 0037 | DBNet; CRNN; TrOCR | 1911.08947; 1507.05717; 2109.10282 |
| 0038 | Depth Anything V2; Depth Anything 3 | 2406.09414; 2511.10647 |
| 0040-0041 | PatchCore; anomalib | 2106.08265; 2202.08341 |

YOLO26 ve Ultralytics sürümleri için resmî belge: https://docs.ultralytics.com (makale yok). LeNet, AlexNet, VGG, Hungarian (Kuhn 1955), Kalman (1960) makaleleri indirilmedi: UDL/D2L ve adla anılır; sayfa numarası verilmez.

## Ortamlar
- CPU: `asama-5/.venv-gpu` içindeki torch hem CPU hem GPU çalışır; ayrı CPU ortamı yok.
- `asama-5/.venv-gpu`: torch cu132 + torchvision, timm, transformers, ultralytics, opencv, scipy, scikit-learn, pandas, pycocotools, lap, scikit-image. Eksik paket gerekirse aynı ortama `pip install` yapılır ve derste sürümüyle yazılır.

## GPU kuralları (zorunlu)
- Makinede canlı bir uygulama GPU'nun ~7 GB'ını kullanır; kalan ~9 GB'tır.
- GPU kullanan her betik şu sarmalayıcıyla çalıştırılır (aynı anda tek GPU süreci, bellek kapısı):
  `C:/iyex/githup/ml-yol-haritasi/asama-5/.venv-gpu/Scripts/python.exe C:/iyex/githup/ml-yol-haritasi/araclar/gpu_calistir.py C:/iyex/githup/ml-yol-haritasi/asama-5/.venv-gpu/Scripts/python.exe <betik.py>`
- Tek çalıştırma 10 dakikayı geçmez; eğitimler kısa (alt küme, az epoch) ve tohum sabit. Tepe GPU belleği 6 GB'ı geçmez (batch küçük, AMP).
- Portlar 8000, 1984, 8554, 8555 yasak.

## Veri ve ağırlık
- Veri `asama-5/veri/`, ağırlıklar `asama-5/agirlik/` (git dışı). Yalnız resmî kaynaktan indirilir (torchvision, timm/Hugging Face resmî depo, Ultralytics, resmî GitHub sürümleri).
- CIFAR-10: `torchvision.datasets.CIFAR10(root="asama-5/veri", download=True)`.
- Tespit: Ultralytics `coco8.yaml`/`coco128.yaml` (küçük) ve COCO val2017 alt kümesi.
- Lisans ve model kartı derste bir satırla yazılır (ör. SAM 3, DINOv3 erişim koşulu). Erişim onayı (gated) gereken ağırlık indirilemezse ders o adımı "bu makinede çalıştırılmadı" diye işaretler ve SABAH-NOTLARI.md'ye eklenmesi için raporda belirtir.
