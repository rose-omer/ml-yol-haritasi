| model | ECE önce | ECE sıcaklık | ECE isotonic | AUC önce | AUC isotonic |
|---|---|---|---|---|---|
| LR | 0.0198 [0.0161; 0.0282] | 0.0204 [0.0171; 0.0290] | 0.0100 [0.0100; 0.0206] | 0.8380 | 0.8373 |
| RF | 0.0616 [0.0567; 0.0676] | 0.0278 [0.0237; 0.0345] | 0.0103 [0.0092; 0.0184] | 0.9222 | 0.9217 |
| GB | 0.0258 [0.0228; 0.0338] | 0.0150 [0.0133; 0.0228] | 0.0129 [0.0105; 0.0200] | 0.9237 | 0.9229 |

Donanım: AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD, yalnız CPU. Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2. Kaynak ölçüm: Aşama 2, Ders 0014 (scikit-learn 1.9.1), test 10000 örnek, %95 yüzdelik bootstrap, B = 1000.
