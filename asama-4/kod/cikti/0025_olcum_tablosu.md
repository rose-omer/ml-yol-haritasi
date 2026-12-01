| Yöntem | Aşama | Toplam s | Kare başına ms |
|---|---|---|---|
| COLMAP | öznitelik | 8.58 | 43.6 |
| COLMAP | eşleme | 76.04 | 386.0 |
| COLMAP | mapper | 102.86 | 522.1 |
| COLMAP | toplam | 187.49 | 951.7 |
| Görsel odometri | öznitelik | 1.731 | 8.79 (medyan) |
| Görsel odometri | eşleme | 2.389 | 11.77 (medyan) |
| Görsel odometri | poz | 1.264 | 6.47 (medyan) |
| Görsel odometri | üçgenleme | 0.720 | 3.84 (medyan) |
| Görsel odometri | toplam | 6.225 | 31.89 (medyan), 39.38 (p95) |
| ORB-SLAM3 | izleme | — | — (bu makinede çalıştırılmadı) |

| Karşılaştırma | Ortak kare | ATE RMSE | RPE(1) öteleme | RPE(1) dönme der | RPE(8) öteleme | Kaydedilen oran |
|---|---|---|---|---|---|---|
| VO -> COLMAP | 185 | 1.2033 | 0.4077 | 0.622 | 1.8875 | 0.939 |
| COLMAP -> yer gerçeği | 197 | 0.0069 | 0.0061 | 0.351 | 0.0127 | 1.000 |
| VO -> yer gerçeği | 185 | 0.0546 | 0.0195 | 0.713 | 0.0850 | 0.939 |
| COLMAP -> yer gerçeği, VO kareleri | 185 | 0.0066 | 0.0064 | 0.356 | 0.0113 | 1.000 |
