## Stereo derinlik — ölçümler

**Kurulum.** [kamera modeli] × 2, 640×480, B = [mm], rijit alüminyum çubuk.
Eş zaman: [donanım tetik / yazılım grab-retrieve], kabul |Δt| ≤ [τ] ms.
SGBM: minDisparity [d0], numDisparities [D], blockSize 5, MODE_SGBM_3WAY.
Ölçüm: OpenCV [sürüm], [işlemci], 16 iş parçacığı; 5 ısınma, 130 kare, medyan ve p95.

**1. Kalibrasyon RMS (px):** sol [..], sağ [..], stereo [..] ([n] çift, 9×6 tahta).
**2. Aşamalar (ms, medyan / p95):** yakalama [..], düzeltme [..], eşleme [..], derinlik [..];
uçtan uca [..] ms = [..] FPS.
**3. Geçersiz disparite:** [..] % (ROI ∩ x ≥ D). Bilinen uzaklık [..] m'de hata [..] %.

| Çözünürlük | D | medyan ms | p95 ms | FPS | geçersiz (x ≥ D) |
|---|---|---|---|---|---|
| ... (cikti/0020_olcum_tablosu.md) |

**Sınırlar.** [denenmeyenler, varsayımlar]
