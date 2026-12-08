# ------------------------------------------------------------------ 2
print("\n=== 2. Çapraz korelasyon mu, evrişim mi? (p=0, s=1, 'valid') ===")
yt = torch_conv(X[None, None], K[None, None], np.zeros(1), 1, 0, 1)[0, 0]
ykor = correlate2d(X, K, mode="valid")
yevr = convolve2d(X, K, mode="valid")
yevr_cevrik = convolve2d(X, K[::-1, ::-1], mode="valid")
print("F.conv2d (3x3 çıktı):\n", yt.astype(int))
print("|F.conv2d - correlate2d|     en büyük:", np.abs(yt - ykor).max())
print("|F.conv2d - convolve2d|      en büyük:", np.abs(yt - yevr).max())
print("|F.conv2d - convolve2d(K çevrik)| en büyük:", np.abs(yt - yevr_cevrik).max())
