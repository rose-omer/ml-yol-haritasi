| Yöntem | MMA@1 | MMA@3 | MMA@5 | Köşe hatası medyan (px) | H doğru @3 px | CPU ms (çık. + eşl.) | GPU ms (çık. + eşl.) | Tanımlayıcı KiB |
|---|---|---|---|---|---|---|---|---|
| SIFT + oran | 0.666 | 0.746 | 0.764 | 0.40 | 0.849 | 27.9 + 2.1 | — | 512 |
| ORB + Hamming | 0.421 | 0.801 | 0.859 | 0.90 | 0.849 | 6.4 + 2.2 | — | 32 |
| SuperPoint + LightGlue | 0.451 | 0.900 | 0.982 | 0.56 | 1.000 | 622.4 + 159.6 | 6.3 + 14.8 | 1024 |
| XFeat + karşılıklı NN | 0.323 | 0.677 | 0.828 | 0.91 | 0.925 | 62.6 + 1.1 | 5.2 + 0.5 | 256 |

53 çift, 640x480 (graf 640x512), N = 1024 nokta/görüntü, MAGSAC eşiği 3.0 px; süre: ısınma 5, tekrar 30, medyan; OpenCV 5.1.0, torch 2.15.0+cu132, lightglue (resmî depo), NVIDIA GeForce RTX 5070 Ti.
