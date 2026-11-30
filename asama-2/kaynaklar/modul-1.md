# Aşama 2, Modül 1 — kaynak notu

Modül: Doğrusal modeller ve düzenlileştirme (Ders 0001-0003).
Araştırma: 2026-11-30. Metinler `asama-2/kaynaklar/metin/` ve `asama-1/kaynaklar/metin/` altında (git'e girmez; "=== SAYFA n ===" PDF sayfasıdır).
ESL PDF'i yazarların sitesi bot denetimi gösterdiği için 2024-09-01 Wayback kopyasından alındı (12. baskı, aynı dosya).

## Kaynaklar

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| ESL | Hastie, Tibshirani, Friedman. The Elements of Statistical Learning, 2. baskı (12. basım) | https://hastie.su.domains/ElemStatLearn/ | asama-2/.../esl.txt |
| PML1 | Murphy. Probabilistic Machine Learning: An Introduction | https://probml.github.io/pml-book/book1.html | asama-1/.../pml1.txt |
| GLMNET | Friedman, Hastie, Tibshirani. Regularization Paths for Generalized Linear Models via Coordinate Descent. J. Stat. Software 33(1), 2010 | https://www.jstatsoft.org/article/view/v033i01 | asama-2/.../glmnet.txt |
| SK | scikit-learn 1.9.1 belgesi (LinearRegression, Lasso, ElasticNet, LogisticRegression) | https://scikit-learn.org/stable/modules/linear_model.html | — |

Sayfa dönüşümü: ESL kitap sayfası = PDF sayfası − 19; PML1 kitap sayfası = PDF sayfası − 30.

## Bölümler

- ESL §3.2 doğrusal regresyon ve en küçük kareler (s. 44): (3.6) \(\hat\beta = (X^\top X)^{-1}X^\top y\); (3.7) \(\hat y = Hy\), şapka matrisi; (3.8) \(\mathrm{Var}(\hat\beta) = (X^\top X)^{-1}\sigma^2\); \(\hat\sigma^2\) tanımı (3.8 sonrası); (3.10) normal dağılım; (3.12) z-skoru; F testi (3.13). §3.2.2 Gauss-Markov teoremi (s. 51). §3.2.3 çoklu regresyon ve Gram-Schmidt.
- ESL §3.4.1 ridge (s. 61): (3.41)-(3.44) kapalı biçim; (3.47) SVD yazımı \(\sum_j u_j \frac{d_j^2}{d_j^2+\lambda}u_j^\top y\); (3.50) \(\mathrm{df}(\lambda) = \sum_j d_j^2/(d_j^2+\lambda)\) (s. 68). Sabit terimin cezalandırılmaması ve girdilerin standartlaştırılması (3.41 sonrası).
- ESL §3.4.2 lasso (3.51)-(3.52) (s. 68); §3.4.3 tartışma, Şekil 3.11 (elmas ve daire geometrisi), Tablo 3.4 (yumuşak eşikleme); (3.54) elastic net cezası (s. 73).
- ESL §3.8.6 yollu koordinat optimizasyonu (s. 92): (3.84) güncelleme, \(S(t,\lambda) = \mathrm{sign}(t)(|t|-\lambda)_+\).
- ESL §7.10 çapraz doğrulama (s. 241); tek standart hata kuralı ESL §3.3, Şekil 3.7 açıklaması (s. 61) ve §7.10.
- ESL §4.4.1 lojistik regresyon uydurma (s. 120): (4.21) skor denklemleri (ilk bileşen \(\sum y_i = \sum p_i\)); (4.24)-(4.25) gradyan ve Hessian; (4.26) Newton adımı ağırlıklı EKK; (4.27) düzeltilmiş yanıt \(z\); (4.28) IRLS amacı.
- GLMNET §2.1 naif ve kovaryans güncellemeleri, (5)-(8); \(\lambda_{max}\) yolun başı (§2.5); elastic net cezası (1)-(2).
- PML1 §10.2.6 IRLS (s. 346); §10.3 çok sınıflı lojistik (s. 350); §11.2 EKK (s. 371); §11.3 ridge (s. 381), §11.3.2 PCA bağı; §11.4 lasso (s. 385), §11.4.3 yumuşak eşikleme, §11.4.4 düzenlileştirme yolu, §11.4.8 elastic net (s. 396); §12 GLM (s. 415): §12.2.3 Poisson, §12.4 MLE.

## Doğrulanmış formüller ve dikkat noktaları

### Ders 0001
- \(\hat\beta = (X^\top X)^{-1}X^\top y\); \(\mathbb E[\hat\beta] = \beta\) (doğrusallık + \(\mathbb E[\varepsilon|X] = 0\)); \(\mathrm{Cov}(\hat\beta) = \sigma^2(X^\top X)^{-1}\) (eşit varyans + ilişkisizlik). Normallik yalnız \(t\) ve \(F\) dağılımları için gerekir.
- **Dikkat (serbestlik derecesi):** ESL \(p\) girdi + sabit terim için \(\hat\sigma^2 = \mathrm{RSS}/(N-p-1)\) yazar. Müfredat \(\mathrm{RSS}/(N-p)\) yazar; burada \(p\) sabit terim dahil sütun sayısıdır. Derste bu eşleme açıkça yazılır.
- İz hilesi: \(\mathbb E[\mathrm{RSS}] = \mathbb E[\varepsilon^\top(I-H)\varepsilon] = \sigma^2\mathrm{tr}(I-H) = \sigma^2(N-p)\).
- Kaldıraç \(h_{ii}\), \(\sum h_{ii} = p\); Cook uzaklığı \(D_i = \frac{e_i^2}{p\hat\sigma^2}\frac{h_{ii}}{(1-h_{ii})^2}\). VIF \(= 1/(1-R_j^2)\).
- Düzeltilmiş \(R^2 = 1 - (1-R^2)\frac{N-1}{N-p}\) (\(p\) sabit dahil).

### Ders 0002
- Ridge: \(\hat\beta_\lambda = (X^\top X + \lambda I)^{-1}X^\top y\). Yanlılık: \(\mathbb E[\hat\beta_\lambda] - \beta = -\lambda(X^\top X+\lambda I)^{-1}\beta\). Kovaryans: \(\sigma^2(X^\top X+\lambda I)^{-1}X^\top X(X^\top X+\lambda I)^{-1}\). SVD ile \(j\). yönde çarpan \(d_j^2/(d_j^2+\lambda)\).
- **Dikkat (sklearn ölçeği):** `Lasso`: \(\frac{1}{2N}\|y-Xw\|^2 + \alpha\|w\|_1\). `ElasticNet`: \(\frac1{2N}\|y-Xw\|^2 + \alpha\rho\|w\|_1 + \frac{\alpha(1-\rho)}{2}\|w\|^2\) (\(\rho\) = `l1_ratio`). `Ridge`: \(\|y-Xw\|^2 + \alpha\|w\|^2\) (\(N\) ile bölünmez). Derste her formülün hangi ölçekte yazıldığı belirtilir.
- Ortalanmış veri ve sklearn ölçeğinde \(\lambda_{max} = \|X^\top y\|_\infty / N\) (lasso); elastic net için \(\|X^\top y\|_\infty/(N\rho)\).
- Koordinat inişi (standartlaştırılmış \(x_j\), \(\frac1N\sum x_{ij}^2 = 1\)): \(\beta_j \leftarrow S\big(\frac1N\sum_i x_{ij}r_i^{(j)}, \lambda\rho\big)/(1 + \lambda(1-\rho))\) (GLMNET (5)); kısmi artık \(r^{(j)} = r + x_j\beta_j\).
- Sklearn karşılaştırmasında `tol` küçük (1e-10), `max_iter` büyük; `fit_intercept` ve standartlaştırma aynı.

### Ders 0003
- ESL (4.24)-(4.26): \(\nabla\ell = X^\top(y-p)\) (log-olabilirlik); kayıp için işaret ters: \(X^\top(p-y)\). Hessian \(X^\top WX\), \(W = \mathrm{diag}(p_i(1-p_i))\). IRLS: \(\beta^{new} = (X^\top WX)^{-1}X^\top Wz\), \(z = X\beta^{old} + W^{-1}(y-p)\).
- Sabit terim varken skor denklemi \(\sum p_i = \sum y_i\) zorlar (ESL (4.21)'den sonraki not).
- **Dikkat (sklearn 1.9):** `penalty` parametresi 1.8'de kullanımdan kalktı; `penalty=None` uyarı verir. Kodda `LogisticRegression(C=np.inf)` kullanılır; derste eşdeğerlik bir cümleyle yazılır.
- Ayrılabilir veri: sınırı koruyan her yön boyunca \(\|\beta\|\to\infty\) olabilirliği artırır; MLE yoktur. L2 terimi sonlu çözüm verir.
- Softmax belirlenemezliği: bütün \(w_k\)'ya aynı vektör eklemek olasılığı değiştirmez; referans sınıf ya da ceza ile giderilir.
- Üstel aile \(p(y|\eta) = h(y)\exp(\eta T(y) - A(\eta))\); \(A'(\eta) = \mathbb E[T]\); kanonik bağ: Gauss kimlik, Bernoulli logit, Poisson log (PML1 §12.2).
- Poisson sapması \(D = 2\sum[y_i\ln(y_i/\mu_i) - (y_i - \mu_i)]\) (\(0\ln0 = 0\)).
- Sınıf ağırlığı: pozitif sınıf ağırlığı \(w_1\), negatif \(w_0\) ile ağırlıklı MLE (sabit terimli, iyi belirlenmiş modelde) log-odds'u \(\ln(w_1/w_0)\) kadar kaydırır; düzeltme sabit terimden bu değeri çıkarmaktır. Derste türetilir; benzetimle doğrulanır.
