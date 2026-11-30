# Aşama 4 — ortak kaynaklar ve kurallar

Araştırma: 2026-11-30. Metinler `asama-4/kaynaklar/metin/` altında (git'e girmez; "=== SAYFA n ===" PDF sayfasıdır).

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| SZ | Szeliski. Computer Vision: Algorithms and Applications, 1. baskı taslağı (3 Eylül 2010) | https://szeliski.org/Book/ | szeliski2010.txt |
| OCV | OpenCV 4.x belgesi (Python): calib3d, imgproc, features2d, video | https://docs.opencv.org/4.x/ | — |
| ZH | Zhang. A Flexible New Technique for Camera Calibration. MSR-TR-98-71 (1998; TPAMI 2000) | https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/ | zhang1998.txt |
| LOWE | Lowe. Distinctive Image Features from Scale-Invariant Keypoints. IJCV 2004 | https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf | lowe2004.txt |
| BM | Baker, Matthews. Lucas-Kanade 20 Years On: A Unifying Framework. IJCV 2004 | https://www.ri.cmu.edu/publications/lucas-kanade-20-years-on-a-unifying-framework/ | bakermatthews2004.txt |
| HS | Horn, Schunck. Determining Optical Flow. MIT AI Memo 572 (1980) / AI 1981 | https://dspace.mit.edu/handle/1721.1/6337 | hornschunck1981.txt |
| SGM | Hirschmüller. Stereo Processing by Semi-Global Matching and Mutual Information. TPAMI 2008 | https://doi.org/10.1109/TPAMI.2007.1166 | sgm2008.txt |
| TRIGGS | Triggs, McLauchlan, Hartley, Fitzgibbon. Bundle Adjustment — A Modern Synthesis (1999) | https://lear.inrialpes.fr/pubs/2000/TMHF00/ | triggs1999.txt |
| COLMAP | Schönberger, Frahm. Structure-from-Motion Revisited. CVPR 2016 | https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html | colmap2016.txt |
| ORBS3 | Campos ve ark. ORB-SLAM3 (2020) | https://arxiv.org/abs/2007.11898 | 2007.11898.txt |
| SP | DeTone, Malisiewicz, Rabinovich. SuperPoint (2017) | https://arxiv.org/abs/1712.07629 | 1712.07629.txt |
| SG | Sarlin ve ark. SuperGlue (2019) | https://arxiv.org/abs/1911.11763 | 1911.11763.txt |
| LG | Lindenberger, Sarlin, Pollefeys. LightGlue (2023) | https://arxiv.org/abs/2306.13643 | 2306.13643.txt |
| RAFT | Teed, Deng. RAFT (2020) | https://arxiv.org/abs/2003.12039 | 2003.12039.txt |
| DUST3R | Wang ve ark. DUSt3R: Geometric 3D Vision Made Easy (2023) | https://arxiv.org/abs/2312.14132 | 2312.14132.txt |
| MAST3R | Leroy, Cabon, Revaud. Grounding Image Matching in 3D with MASt3R (2024) | https://arxiv.org/abs/2406.09756 | 2406.09756.txt |
| VGGT | Wang ve ark. VGGT: Visual Geometry Grounded Transformer (2025) | https://arxiv.org/abs/2503.11651 | 2503.11651.txt |

SZ kitap sayfası = PDF sayfası − 22.

SZ bölümleri: §2.1.3-2.1.4 3B dönüşüm ve dönmeler (Rodrigues (2.34) civarı); §2.1.5 3B→2B izdüşüm, iç parametre; §2.1.6 lens bozulması; §2.3 dijital kamera: §2.3.1 örnekleme ve örtüşme, §2.3.2 renk (Bayer, beyaz dengesi, gama, XYZ, Lab, YCbCr), §2.3.3 sıkıştırma; §3.2 doğrusal filtreleme (§3.2.1 ayrılabilir); §3.3 komşuluk işleçleri (medyan, bilateral, morfoloji); §3.4 Fourier; §3.5 piramitler ve ara değerleme; §4.1 nokta ve yamalar (§4.1.1 Harris, Shi-Tomasi; §4.1.2 tanımlayıcı; §4.1.3 eşleme); §4.2 kenarlar (Canny); §6.1 öznitelik tabanlı hizalama (§6.1.4 RANSAC); §6.2 poz kestirimi; §6.3 kalibrasyon; §7.1 üçgenleme; §7.2 iki kare SfM (sekiz nokta, esas matris); §7.4 demet ayarı (§7.4.1 seyreklik); §8.1 öteleme hizalama ve faz korelasyonu (§8.1.2); §8.4 optik akış; §11.1 epipolar geometri ve düzeltme; §11.3-11.5 stereo eşleme (yerel ve küresel).

## Ortak kurallar (dikkat)
- **Kamera yok.** Müfredattaki "kamera karesi / kendi kamera" yerine `asama-4/veri/opencv/` örnekleri kullanılır: `left01..14.jpg`, `right01..14.jpg` (satranç tahtası, 9×6 iç köşe, stereo çift), `aloeL/R.jpg` (stereo), `box.png`, `box_in_scene.png`, `graf1/3.png`, `building.jpg`, `vtest.avi` (video), `chessboard.png`, `sudoku.png`, `fruits.jpg`, `baboon.jpg`, `messi5.jpg`, `left_intrinsics.yml`, `stereo_calib.xml`. Derste "bu derste kamera karesi yerine OpenCV örnek görüntüsü" diye yazılır. `veri/` git'e girmez; kodun başında dosya yoksa indirme adresi yazdırılır (`https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/<ad>`).
- Sentetik veri her zaman tercih edilir (bilinen gerçek değerle doğrulama).
- **OpenCV sürümü 5.1.0** (opencv-contrib-python 5.1.0.95; pip en yenisini kurdu). Kullanılan bütün Python adları (calibrateCamera, findHomography, USAC_MAGSAC, StereoSGBM_create, fisheye, ximgproc, solvePnPRansac vb.) bu sürümde denendi, mevcut. Belge bağlantısı 4.x verilir; 5.x farkı görülürse derste yazılır. `cv2.cuda` modülü var ama pip paketinde CUDA desteği yoktur (aygıt sayısı 0); derste denenir.
- Süre ölçümünde ısınma + tekrar + medyan; sayılar bu makineye özgüdür.
