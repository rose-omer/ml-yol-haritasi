# Aşama 4, Modül 4 — kaynak notu (Ders 0014-0020)

Ortak kaynaklar: `ortak.md`. SZ §7.1-7.2 (üçgenleme, iki kare SfM, sekiz nokta, Hartley normalleştirmesi, esas matris ayrıştırması), §11.1 (epipolar geometri, §11.1.1 düzeltme), §11.3-11.5 (benzerlik ölçüleri, yerel yöntemler, küresel eniyileme); SGM (Hirschmüller 2008); OCV calib3d (findFundamentalMat yöntemleri FM_7POINT/FM_8POINT/FM_RANSAC/FM_LMEDS/USAC_*, findEssentialMat, recoverPose, triangulatePoints, stereoCalibrate, stereoRectify, stereoRectifyUncalibrated, StereoBM, StereoSGBM, reprojectImageTo3D), ximgproc (DisparityWLSFilter, contrib).

## SGM bölümleri
- §3.1 piksel bazlı maliyet (MI; derste census/SAD yeterli); §3.2 (yaklaşık) küresel eniyileme: enerji \(E(D)\), \(P_1\), \(P_2\), yol yinelemesi \(L_r(p,d) = C(p,d) + \min(L_r(p-r,d), L_r(p-r,d\pm1)+P_1, \min_i L_r(p-r,i)+P_2) - \min_k L_r(p-r,k)\); §3.3 disparite hesabı, sol-sağ denetimi; §3.4 çok taban çizgili; §4 sonradan işleme (benek süzme vb.). Denklem numaralarını metinden al.

## Dikkat
- Hartley-Zisserman kitabı indirilemedi (ücretli). \(F\), \(E\), dört çözüm, Hartley-Sturm için SZ §7.1-7.2 ve OCV belgesi kaynak; Nistér 2004 ve Hartley 1997 makaleleri adla anılır ama bölüm numarası verilmez.
- \(E = U\mathrm{diag}(1,1,0)V^\top\), \(W = \begin{bmatrix}0&-1&0\1&0&0\0&0&1\end{bmatrix}\): \(R \in \{UWV^\top, UW^\top V^\top\}\), \(t = \pm u_3\).
- `cv2.triangulatePoints(P1, P2, x1, x2)`: girdi 2×N, çıktı 4×N homojen; dördüncü bileşene bölünür.
- `StereoSGBM` disparite çıktısı `int16` ve 16 ile çarpılmış (4 kesir biti); \(Z = fB/d\) için 16'ya bölünür. `numDisparities` 16'nın katı.
- \(\Delta Z \approx Z^2\Delta d/(fB)\).
- **Stereo veri (kamera çifti yok):** `left*/right*.jpg` (satranç tahtası stereo çifti: stereoCalibrate için) ve `aloeL/R.jpg` (düzeltilmiş çift; disparite). Proje 0020 "kendi kamera çiftinde" yapılamaz: bu çiftlerle hat kurulur, "canlı yakalama" adımları kod olarak verilip "bu makinede kamera yok, çalıştırılmadı" diye işaretlenir; FPS ölçümü kayıtlı karelerle yapılır. Bilinen uzaklık doğrulaması satranç tahtası kare sayısıyla (ölçek keyfi birim) yapılır.
