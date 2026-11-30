# Aşama 5, Modül 5 — kaynak notu (Ders 0014-0021)

Ortak: `ortak.md`. Kaynak: Faster R-CNN (1506.01497 §3.1 RPN, çapalar, kayıp (1), kutu parametreleştirmesi (2)); FPN (1612.03144 §3-4); YOLO (1506.02640 §2), YOLOv3 (1804.02767 §2.1), YOLOv7 (2207.02696); odak kaybı (1708.02002 §3 (1)-(5), §4 RetinaNet); class-balanced (1901.05555 §3, etkin örnek sayısı \(E_n = (1-\beta^n)/(1-\beta)\)); DETR (2005.12872 §3.1 küme kaybı (1)-(2), Macar eşleme, GIoU + L1 kutu kaybı); Deformable DETR (2010.04159 §4.1); RT-DETR (2304.08069 §4: verimli hibrit kodlayıcı, belirsizlik-minimal sorgu seçimi); D-FINE (2410.13842 §3: FDR, GO-LSD); RF-DETR (2511.09554: NAS, DINOv2 omurga). UDL ve D2L nesne tespiti bölümleri; COCO değerlendirme tanımları için pycocotools belgesi. Bölüm ve denklem numaralarını metinden doğrula.

## Dikkat
- mAP@[.5:.95]: 10 IoU eşiği, 101 noktalı ara değerleme (COCO), alan bazlı (small/medium/large). Sıfırdan değerlendirici `pycocotools.cocoeval.COCOeval` ile birebir eşleşmeli; fark varsa nedeni yazılır.
- Kutu kodlama (Faster R-CNN (2)): \(t_x = (x - x_a)/w_a\), \(t_w = \log(w/w_a)\); torchvision `BoxCoder` ağırlıkları (10, 10, 5, 5) ayrıca belirtilir.
- `torchvision.ops.roi_align(..., aligned=True)` yarım piksel kaydırması.
- Odak kaybı \(FL(p_t) = -\alpha_t(1-p_t)^\gamma\log p_t\), \(\gamma = 2\), \(\alpha = 0{,}25\).
- Logit ayarlama (Menon ve ark. 2021) indirilmedi; \(f_y(x) - \tau\log\pi_y\) derste türetilir, adla anılır.
- Macar algoritması: Kuhn (1955) ve Munkres (1957) adla; \(O(n^3)\) sürüm; `scipy.optimize.linear_sum_assignment` ile toplam maliyet aynı olmalı.
- **YOLO26:** Ultralytics resmî belgesinden (docs.ultralytics.com) model adı ve NMS'siz tasarım doğrulanır; kurulu `ultralytics` sürümü derste yazılır. Ağırlık adı (ör. `yolo26n.pt`) denenir; yoksa mevcut en yeni YOLO kullanılır ve raporda belirtilir.
- RT-DETR: Ultralytics `RTDETR("rtdetr-l.pt")` ya da HF `PekingU/rtdetr_r18vd`; D-FINE: HF `ustc-community/dfine-*` (transformers `DFineForObjectDetection`). Kurulu sürümde dene.
- Proje 0021: COCO val2017 alt kümesi (ör. 500 görüntü), `asama-5/veri/coco/`; görüntüler ve `instances_val2017.json` resmî COCO adresinden (images.cocodataset.org). Gecikme GPU'da `gpu_calistir.py` ile, batch 1, 640.
