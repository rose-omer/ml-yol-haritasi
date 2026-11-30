# Aşama 2, Modül 4 — kaynak notu

Modül: Çekirdek yöntemleri, Gauss süreçleri ve hiperparametre arama (Ders 0015-0018).
Araştırma: 2026-11-30. Metinler `asama-2/kaynaklar/metin/` altında (git'e girmez; "=== SAYFA n ===" PDF sayfasıdır).
PRML ve SMO raporu Microsoft sitesi 403 verdiği için Wayback kopyasından alındı (aynı dosyalar).

## Kaynaklar

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| PRML | Bishop. Pattern Recognition and Machine Learning (2006) | https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/ | prml.txt |
| GPML | Rasmussen, Williams. Gaussian Processes for Machine Learning (2006) | https://gaussianprocess.org/gpml/ | gpml.txt |
| ESL | Hastie, Tibshirani, Friedman. The Elements of Statistical Learning | https://hastie.su.domains/ElemStatLearn/ | esl.txt |
| RR | Rahimi, Recht. Random Features for Large-Scale Kernel Machines. NIPS 2007 | https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines | rahimi2007.txt |
| SMO | Platt. Sequential Minimal Optimization. MSR-TR-98-14 (1998) | https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/ | smo1998.txt |
| BB | Bergstra, Bengio. Random Search for Hyper-Parameter Optimization. JMLR 13 (2012) | https://www.jmlr.org/papers/v13/bergstra12a.html | bergstra2012.txt |
| SNOEK | Snoek, Larochelle, Adams. Practical Bayesian Optimization of Machine Learning Algorithms. NIPS 2012 | https://arxiv.org/abs/1206.2944 | 1206.2944.txt |
| TPE | Bergstra, Bardenet, Bengio, Kégl. Algorithms for Hyper-Parameter Optimization. NIPS 2011 | https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization | tpe2011.txt |
| HB | Li ve ark. Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization. JMLR 2018 | https://arxiv.org/abs/1603.06560 | 1603.06560.txt |
| ASHA | Li ve ark. A System for Massively Parallel Hyperparameter Tuning. MLSys 2020 | https://arxiv.org/abs/1810.05934 | 1810.05934.txt |
| OPT | Akiba ve ark. Optuna: A Next-generation Hyperparameter Optimization Framework. KDD 2019 | https://arxiv.org/abs/1907.10902 | 1907.10902.txt |

Sayfa dönüşümü: PRML kitap sayfası = PDF sayfası − 20; ESL − 19. GPML'de denklem ve bölüm numarası kullanılır.

## Bölümler

- PRML §6.1 dual gösterim (çekirdek ridge, (6.2)-(6.9)); §6.2 çekirdek kurma, kurallar (6.13)-(6.22) (s. 296), Gauss çekirdeğinin geçerliliği (6.23)-(6.25); §6.4 Gauss süreçleri: §6.4.2 GP regresyonu (6.62) \(C = K + \beta^{-1}I\), öngörü (6.66)-(6.67) (s. 308); §6.4.3 hiperparametre öğrenme (6.69)-(6.70); §6.4.5 GP sınıflandırma, §6.4.6 Laplace yaklaşımı.
- PRML §7.1 en büyük marjlı sınıflandırıcı: birincil (7.6)-(7.7), dual (7.10)-(7.11), KKT (7.14)-(7.16), sapma (7.18); §7.1.1 örtüşen sınıflar: dual (7.32), kutu kısıtı (7.33), destek vektörleri ve sapma (7.37); §7.1.2 lojistik ile ilişki (menteşe kaybı, Şekil 7.5); §7.1.3 çok sınıflı SVM; §7.1.4 SVR, \(\epsilon\)-duyarsız kayıp, (7.56) ve sonrası.
- PRML §12.3 çekirdek PCA (s. 586): merkezlenmiş Gram (12.85).
- ESL §5.8 RKHS ve temsilci teoremi; §12.3 SVM ve çekirdekler.
- GPML §2.1 ağırlık uzayı görüşü; §2.2 fonksiyon uzayı: gürültülü öngörü (2.22)-(2.24), (2.25)-(2.26) tek nokta; Algoritma 2.1 Cholesky ile öngörü ve log marjinal olabilirlik; (2.30) log marjinal olabilirlik; §2.6 ağırlık ve fonksiyon görüşü bağı. §4.2 kovaryans fonksiyonları: SE, Matérn (4.14), periyodik; §4.2.4 kurallar. §5.4.1 marjinal olabilirlik (5.8) ve gradyanı (5.9). §3.4 GP sınıflandırmada Laplace yaklaşımı. §6.1 RKHS (s. 129-132), §6.2 temsilci teoremi (s. 132), §6.4.1 çekirdek ridge ile ilişki. GPML kitap sayfası = PDF sayfası − 18. §8 yaklaşık yöntemler (indüklenen noktalar).
- RR Algoritma 1: rastgele Fourier öznitelikleri; Bochner teoremi (Teorem 1); Rastgele ikili kutulama (Algoritma 2, kapsam dışı).
- SMO §2: iki Lagrange çarpanının analitik çözümü, kırpma sınırları \(L, H\); \(\eta = K_{11} + K_{22} - 2K_{12}\); sapma güncellemesi; §2.2 sezgisel seçim.
- BB §2 etkin boyut sezgisi (Şekil 1, ızgara ve rastgele düzen); \(1 - 0{,}95^n\) argümanı (§2.1 civarı; metinden doğrula).
- SNOEK §2: GP önseli, edinim fonksiyonları; EI kapalı biçimi (§2.2), UCB.
- TPE §4: \(l(x)\), \(g(x)\) ve \(\gamma\) kantili; EI'nin \(l/g\) oranıyla orantılı olması.
- HB Algoritma 1 (Hyperband), içteki ardışık yarılama (SuccessiveHalving); \(R\), \(\eta\), \(s_{max}\).
- ASHA Algoritma 1-2: eşzamansız terfi.
- OPT §2 tanımla-çalıştır (define-by-run) API; §3 budama; §4 örnekleme.

## Doğrulanmış ayrıntılar ve dikkat noktaları

- **Dikkat (RBF ölçeği):** sklearn `rbf_kernel` ve `RBFSampler` \(k = \exp(-\gamma\|x-x'\|^2)\) kullanır; RFF'de \(\omega \sim \mathcal N(0, 2\gamma I)\), \(z(x) = \sqrt{2/D}\cos(\omega^\top x + b)\), \(b \sim U[0, 2\pi]\). GPML ve PRML \(\exp(-\|x-x'\|^2/(2\ell^2))\) yazar (\(\gamma = 1/(2\ell^2)\)). Derste her formülün ölçeği yazılır.
- sklearn `KernelRidge(alpha=λ)`: \(\alpha = (K + \lambda I)^{-1}y\) (\(N\) ile bölme yok).
- sklearn `SVC`: `dual_coef_` = \(y_i\alpha_i\) (yalnız destek vektörleri), `support_`, `intercept_`; `decision_function` = \(\sum_i y_i\alpha_i k(x_i, x) + b\).
- sklearn `GaussianProcessRegressor(alpha=σ_n²)` gürültüyü köşegene ekler; karşılaştırmada `optimizer=None` ve aynı çekirdek parametreleri; `normalize_y=False`.
- EI (en küçültme, en iyi değer \(f^*\)): \(EI = (f^* - \mu)\Phi(Z) + \sigma\phi(Z)\), \(Z = (f^* - \mu)/\sigma\).
- \(n\) rastgele denemede en az birinin en iyi %5'e girme olasılığı \(1 - 0{,}95^n\); \(n = 60\) için ≈ 0,954.
- **Dikkat (Optuna 5.1):** `optuna.integration.LightGBMPruningCallback` ayrı `optuna-integration` paketindedir ve kurulu değildir. Budama `trial.report(değer, adım)` + `trial.should_prune()` ile elle yazılır (LightGBM `callbacks` içinde ya da ağaç sayısını kademeli artırarak). `optuna.pruners.HyperbandPruner`, `optuna.samplers.TPESampler` mevcut (denendi).
- Kurulu: optuna 5.1.0, lightgbm 4.7.0.
