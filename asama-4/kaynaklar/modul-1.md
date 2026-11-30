# Aşama 4, Modül 1 — kaynak notu (Ders 0001-0004)

Ortak kaynak tablosu, SZ bölümleri ve "kamera yok" kuralı: `ortak.md`. Bu not yalnız modüle özgü ayrıntıları verir.

Kaynaklar: SZ §2.1.3-2.1.6, §2.3 (özellikle §2.3.2 renk); OCV "Camera Calibration and 3D Reconstruction" (calib3d: `projectPoints`, `Rodrigues`, `undistortPoints`, `initUndistortRectifyMap`, `getOptimalNewCameraMatrix`, `cv2.fisheye`), OCV "Color conversions" (imgproc: RGB↔YCrCb, HSV, Lab, YUV, Bayer).

## Doğrulanacak formüller ve dikkat
- Kamera merkezi \(C = -R^\top t\); \(P = K[R|t]\), 11 serbestlik (12 − ölçek). FOV: \(2\arctan(W/(2f_x))\).
- Rodrigues: \(R = I + \sin\theta[k]_\times + (1-\cos\theta)[k]_\times^2\) (SZ §2.1.4). `cv2.Rodrigues` vektör ↔ matris.
- **OpenCV bozulma sırası:** `distCoeffs = (k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4[, τx, τy]]]])`. Model: \(x_d = x(1 + k_1r^2 + k_2r^4 + k_3r^6) + 2p_1xy + p_2(r^2 + 2x^2)\), \(y_d = y(\cdot) + p_1(r^2 + 2y^2) + 2p_2xy\) (normalleştirilmiş koordinatta). OCV calib3d sayfasındaki formülle birebir karşılaştır.
- `cv2.fisheye` (Kannala-Brandt): \(\theta_d = \theta(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)\), 4 katsayı.
- `cv2.undistortPoints` yinelemelidir; varsayılan yineleme sayısı OCV belgesinden; `P` verilmezse normalleştirilmiş koordinat döner.
- sRGB: \(c \le 0{,}0031308 \Rightarrow 12{,}92c\), değilse \(1{,}055c^{1/2{,}4} - 0{,}055\).
- BT.601 \(Y = 0{,}299R + 0{,}587G + 0{,}114B\); BT.709 \(0{,}2126/0{,}7152/0{,}0722\). Sınırlı aralık Y: 16-235, C: 16-240.
- **OpenCV 8 bit kodlamaları:** HSV'de \(H \in [0, 180)\); Lab'de \(L \cdot 255/100\), \(a + 128\), \(b + 128\). `COLOR_YUV2BGR_NV12` hangi katsayı ve aralığı kullanır: sayısal deneyle bul ve derste yaz (tahmin etme).
- **Bayer adları:** OpenCV `COLOR_BayerBG2BGR` vb. adlandırma desene göre kafa karıştırıcıdır; sentetik desenle deneyip hangi sabitin doğru olduğunu derste göster.
- Atış gürültüsü: elektron sayısı Poisson, varyans = ortalama.
