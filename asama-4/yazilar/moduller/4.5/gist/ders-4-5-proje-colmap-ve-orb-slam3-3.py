## 200 karelik videoda COLMAP ve ORB-SLAM3 — ölçümler

**Veri.** [kamera], 640×480, [FPS], [süre] s, [M] kare. Seçim: 200 pencere, pencerenin en keskini
(Laplace varyansı), yerel medyanın %50'si altı elenir -> [N] kare.
**Kalibrasyon.** fx fy cx cy = [..]; k1 k2 p1 p2 k3 = [..]. COLMAP: bozulması giderilmiş kare,
PINHOLE, odak sabit. ORB-SLAM3: özgün kare + aynı katsayılar (yaml).
**Ölçüm.** [işlemci], [iş parçacığı], COLMAP/pycolmap [sürüm], ORB-SLAM3 [commit]; VO 3 tekrar, medyan.

| | COLMAP | ORB-SLAM3 |
|---|---|---|
| ATE RMSE (Sim(3), başvuru: [COLMAP / yer gerçeği]) | [..] | [..] |
| RPE h=1 / h=8 | [..] | [..] |
| Kaydedilen kare oranı | [..] | [..] |
| Ortalama yeniden projeksiyon hatası (tanım) | [..] | [..] |
| Toplam süre / kare başına ms | [..] | [..] |

Aşama süreleri: cikti/0025_olcum_tablosu.md
**Başarısızlık.** Kayıp kareler [..]: açısal hız [..] der/s, keskinlik [..]. Başlatma çifti [..].
**Sınırlar.** [çalıştırılmayanlar, varsayımlar]
