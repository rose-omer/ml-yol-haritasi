# Aşama 4, Modül 3 — kaynak notu (Ders 0009-0013)

Ortak kaynaklar: `ortak.md`. LOWE, ZH, SZ §4.1.2-4.1.3, §6.1.4, §6.3; OCV features2d (SIFT_create, ORB_create, BFMatcher, FlannBasedMatcher), calib3d (findHomography, USAC, findChessboardCorners, cornerSubPix, calibrateCamera, drawChessboardCorners).

## LOWE bölümleri
- §3 ölçek uzayında uç değer: DoG, \(D \approx (k-1)\sigma^2\nabla^2 G\) (§3, (1)-(2) civarı); §3.1 26 komşu; §3.2-3.3 örnekleme sıklığı (oktav başına 3 ölçek, \(\sigma = 1{,}6\)).
- §4 doğru konum: Taylor açılımı ve \(\hat x = -\frac{\partial^2 D}{\partial x^2}^{-1}\frac{\partial D}{\partial x}\); \(|D(\hat x)| < 0{,}03\) eleme; §4.1 kenar: \(\mathrm{Tr}(H)^2/\mathrm{Det}(H) < (r+1)^2/r\), \(r = 10\).
- §5 yönelim: 36 kutu, %80 tepe kuralı.
- §6 tanımlayıcı: 4×4×8 = 128, üç doğrusal ağırlık, birim normalleştirme, 0,2 kırpma, yeniden normalleştirme.
- §7.1 oran testi: 0,8.
- Numara ve eşikleri metinden doğrula.

## ZH (Zhang; makalede \(K\) yerine \(A\))
- §2.2-2.3 homografi ve kısıtlar (2)-(4); §3.1 kapalı çözüm: \(B = A^{-\top}A^{-1}\) (5), \(b\) (6), \(v_{ij}\) (7), görüntü başına iki denklem (8), \(Vb = 0\) (9); Ek B: \(B\)'den iç parametre; §3.1 dış parametreler ve en yakın dönme matrisi (Ek C); §3.2 MLE (10) ve Levenberg-Marquardt; §3.3 radyal bozulma.

## Dikkat
- ORB makalesi indirilemedi; ORB için OCV belgesi ve SZ §4.1 kaynak alınır. Yoğunluk merkezi: \(m_{pq} = \sum x^py^qI(x,y)\), \(\theta = \operatorname{atan2}(m_{01}, m_{10})\).
- RANSAC yineleme: \(N = \ln(1-p)/\ln(1-w^s)\).
- `cv2.findHomography(src, dst, cv2.RANSAC, eşik)` ve `cv2.USAC_MAGSAC`; maske iç değer döner.
- `cv2.calibrateCamera` dönüşünün ilki RMS yeniden projeksiyon hatasıdır (piksel).
- Satranç tahtası: `left*.jpg` 9×6 iç köşe; kare boyu bilinmez → birim kare (ölçek keyfi) diye yazılır.
- Kalibrasyon kendi kamerada yapılamaz: `left*.jpg` setiyle yapılır; derste belirtilir.
