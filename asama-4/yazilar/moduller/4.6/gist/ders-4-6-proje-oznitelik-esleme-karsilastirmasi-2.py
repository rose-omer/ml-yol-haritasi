## Öznitelik eşleme karşılaştırması

**Küme.** [n] taban kare ([kamera], [çözünürlük]); her birinden rastgele homografi
(±15°, ölçek 0.85-1.15, köşe ±%15) × {yalnız geometri, ışık, gece} × 2 = [..] sentetik çift.
Gerçek çiftler: [düz yüzey / sabit kamera gündüz-gece / PTZ], yer gerçeği [kaynak].
**Adalet.** 640x480 gri; N = 1024 nokta/görüntü; SIFT oran 0.8; ORB karşılıklı denetim;
LightGlue varsayılan (filter 0.1); XFeat karşılıklı NN; MAGSAC 3 px, güven 0.999.
**Ölçüm.** [işlemci], [GPU], OpenCV [..], torch [..]; ısınma 5, tekrar 30, medyan;
kare başına = çıkarma + eşleme (akış).

| Yöntem | MMA@1 | MMA@3 | MMA@5 | Köşe hatası medyan (px) | H doğru @3 px | CPU ms | GPU ms | Tanımlayıcı KiB |
|---|---|---|---|---|---|---|---|---|
| ... (cikti/0028_sonuc_tablosu.md) |

**Sınırlar.** [gece benzetim mi gerçek mi], [sabit kamerada hareketli nesne], [tek RANSAC eşiği].
