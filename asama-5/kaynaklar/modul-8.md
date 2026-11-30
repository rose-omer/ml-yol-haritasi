# Aşama 5, Modül 8 — kaynak notu (Ders 0028-0034)

Ortak: `ortak.md`. Kaynak: SORT (1602.00763 §3: sabit hız Kalman durumu \([u, v, s, r, \dot u, \dot v, \dot s]\), Macar, IoU eşiği); HOTA (2009.07736: DetA, AssA, LocA; \(\mathrm{HOTA}_\alpha = \sqrt{\mathrm{DetA}_\alpha \cdot \mathrm{AssA}_\alpha}\)); FaceNet (1503.03832 §3.1 üçlü kayıp); ArcFace (1801.07698 §3 toplamsal açısal marj); ReID Bag of Tricks (1903.07071: BNNeck, warmup, random erasing, etiket yumuşatma, merkez kaybı); DeepSORT (1703.07402 §2: Mahalanobis kapısı, görünüm kosinüs uzaklığı, kademeli eşleme); ByteTrack (2110.06864 §3: düşük skorlu kutularla ikinci eşleme, Algoritma 1); BoT-SORT (2206.14651 §3: Kalman durumu \((x, y, w, h)\), kamera hareketi telafisi, IoU-ReID birleşimi); OC-SORT (2203.14360 §3: ORU, OCM, OCR). Numaraları metinden doğrula.

## Dikkat
- Kalman türetmesi: PML1'de "Kalman" ara (asama-1/kaynaklar/metin/pml1.txt; doğrusal Gauss durum uzayı modeli bölümü). Bulunamazsa türetme derste tam yapılır (Bayes güncellemesi + Gauss koşullama, Aşama 1 Ders 0008).
- MOTA \(= 1 - \frac{FN + FP + IDSW}{GT}\); IDF1 \(= \frac{2\,IDTP}{2\,IDTP + IDFP + IDFN}\).
- **Veri:** MOT17 (`asama-5/veri/MOT17/`, motchallenge.net resmî zip) — eğitim dizilerinin GT'siyle. TrackEval: GitHub JonathonLuiten/TrackEval (pip'te yoksa depo `asama-5/veri/TrackEval` altına klonlanır). Algılayıcı: MOT17'nin verdiği hazır tespitler (DPM/FRCNN/SDP) ya da Ultralytics YOLO.
- **Market-1501'in resmî indirme adresi yok:** 0031'de ReID verisi MOT17 GT kutularından kesilen yaya kırpıntılarıyla kurulur (kimlik = GT iz kimliği; eğitim ve sorgu/galeri dizilere göre ayrılır). Derste bu yerine geçme açıkça yazılır.
- CIFAR-100 torchvision ile indirilir.
