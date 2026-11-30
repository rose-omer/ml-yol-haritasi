# Aşama 4, Modül 2 — kaynak notu (Ders 0005-0008)

Ortak kaynaklar: `ortak.md`. SZ §3.2-3.5, §4.1.1, §4.2.1, §8.1.2; OCV imgproc (filter2D, GaussianBlur, getGaussianKernel, bilateralFilter, medianBlur, morphologyEx, integral, Sobel, Scharr, Laplacian, Canny, cornerHarris, goodFeaturesToTrack, pyrDown/pyrUp, resize, phaseCorrelate, LUT), features2d (FastFeatureDetector), core (UMat, setNumThreads, getTickCount).

## Dikkat
- `cv2.filter2D` çapraz korelasyon yapar (çekirdeği çevirmez); varsayılan sınır `BORDER_REFLECT_101`. Konvolüsyonla karşılaştırırken çekirdek çevrilir.
- `GaussianBlur(ksize=(0,0), sigmaX=s)` çekirdek boyunu \(\sigma\)'dan hesaplar; formül OCV `getGaussianKernel` belgesinden alınır.
- Ayrılabilirlik: \(k \times k\) çekirdek \(k^2\) yerine \(2k\) çarpma.
- Harris: \(R = \det M - k\,\mathrm{tr}(M)^2\), tipik \(k \in [0{,}04;\ 0{,}06]\). `cornerHarris(blockSize, ksize, k)`'nın türev ölçeklemesi NumPy sürümünden farklı olabilir; karşılaştırmada ilişki (oran) gösterilir.
- Canny: `cv2.Canny(img, t1, t2, L2gradient=False)` varsayılanı \(|g_x| + |g_y|\) kullanır.
- `pyrDown` 5×5 çekirdek \([1,4,6,4,1]^\top[1,4,6,4,1]/256\).
- `phaseCorrelate` alt piksel kayma ve yanıt döndürür; işaret kuralını sentetik kaydırmayla doğrula.
- `cv2.cuda` pip paketinde yoktur (`cv2.cuda.getCudaEnabledDeviceCount()` 0 döner ya da modül eksik); derste denenir ve sonuç yazılır.
- Süre ölçümü: ısınma + ≥ 20 tekrar, medyan ve p95.
