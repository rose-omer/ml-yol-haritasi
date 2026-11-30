# Aşama 1, Modül 3 — kaynak notu

Modül: Konveks optimizasyon ve SGD kuramı (Ders 0009-0011).
Araştırma: 2026-11-30. Kitap metni `kaynaklar/metin/` altında (git'e girmez; "=== SAYFA n ===" PDF sayfasıdır). Makaleler iç tarayıcıda (ar5iv / arXiv HTML) okundu.

## Kaynaklar

| Kısa ad | Kaynak | Adres |
|---|---|---|
| BV | Boyd, Vandenberghe. Convex Optimization (2004) | https://web.stanford.edu/~boyd/cvxbook/ |
| PML1 | Murphy. Probabilistic Machine Learning: An Introduction (18 Nisan 2025) | https://probml.github.io/pml-book/book1.html |
| BCN | Bottou, Curtis, Nocedal. Optimization Methods for Large-Scale Machine Learning. SIAM Review 2018 | https://arxiv.org/abs/1606.04838 |
| MHB | Mandt, Hoffman, Blei. Stochastic Gradient Descent as Approximate Bayesian Inference. JMLR 2017 | https://arxiv.org/abs/1704.04289 |
| KNS | Karimi, Nutini, Schmidt. Linear Convergence of Gradient and Proximal-Gradient Methods Under the Polyak-Łojasiewicz Condition (2016) | https://arxiv.org/abs/1608.04636 |
| GG | Garrigos, Gower. Handbook of Convergence Theorems for (Stochastic) Gradient Methods (2023) | https://arxiv.org/abs/2301.11235 |
| WCP | Wang, Carreira-Perpiñán. Projection onto the probability simplex: An efficient algorithm with a simple proof (2013) | https://arxiv.org/abs/1309.1541 |
| GOY | Goyal ve ark. Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017) | https://arxiv.org/abs/1706.02677 |

Sayfa dönüşümü: BV kitap sayfası = PDF sayfası − 14; PML1 kitap sayfası = PDF sayfası − 30.

Bölümler:
- BV §2.1 konveks küme (s. 21); §3.1.3 birinci mertebe koşul, (3.2), ispat (3.4) ile tek boyuttan (s. 69-70); §3.1.4 ikinci mertebe koşul (s. 71); §3.1.8 Jensen (3.5) (s. 77); §3.2.1 negatif olmayan ağırlıklı toplam, §3.2.2 afin bileşke, §3.2.3 nokta bazlı maksimum (s. 79-80).
- BV §4.2.2 yerel ve global optimum (s. 138).
- BV §5.1 Lagrange (problem (5.1), s. 215); §5.1.2 dual fonksiyon (s. 216), alt sınır (5.2); dual problem (5.16) (s. 223); §5.2.2 zayıf dualite (s. 225); §5.2.3 güçlü dualite ve Slater (5.27) (s. 226); ispatı §5.3.2 (s. 234-235); §5.5.2 tümleyen gevşeklik (5.48) (s. 242); §5.5.3 KKT (5.49) (s. 243).
- BV §9.1.2 güçlü konveklik: (9.7) \(\nabla^2 f \succeq mI\), (9.8), (9.9) \(p^\star \ge f(x) - \frac{1}{2m}\|\nabla f\|^2\), (9.12)-(9.13) üst sınır \(M\), (9.14), (9.15) koşul sayısı (s. 459-461). §9.3.1 gradyan yöntemi yakınsaması, (9.18) \(c = 1 - m/M\) (s. 466-467).
- BV §A.1.6 dual norm (s. 637).
- PML1 §8.1.3 konveks ve konveks olmayan optimizasyon (s. 277); §8.2.3 yakınsama hızları (s. 286); §8.4 SGD (s. 292); §8.4.3 öğrenme oranı seçimi, Robbins-Monro (8.61) (s. 295); §8.4.5 varyans azaltma, SVRG (8.66) (s. 297); §8.5.2 KKT (s. 304); §8.6.1 izdüşümlü gradyan inişi (s. 308).
- BCN §4.1 iki temel önsav: Varsayım 4.1 (Lipschitz gradyan), (4.3) iniş önsavı eşitsizliği; Varsayım 4.3 birinci ve ikinci moment sınırları (4.7a)-(4.8), (4.9) \(M_G = M_V + \mu_G^2\); Önsav 4.4 (4.10a)-(4.10b). §4.2 güçlü konveks: Varsayım 4.5 (4.11), (4.12) \(2c(F - F^*) \le \|\nabla F\|^2\); Teorem 4.6 sabit adım (4.13)-(4.14); Robbins-Monro (4.19); Teorem 4.7 azalan adım \(\alpha_k = \beta/(\gamma+k)\) (4.20)-(4.22). §4.3 genel amaç: Teorem 4.8 (4.27)-(4.28), Teorem 4.10 (4.30). §5 gürültü azaltma (§5.3.1 SVRG); §6 ikinci mertebe yöntemler.
- MHB §3: Varsayım 1-4, (6)-(13); OU süreci (11); durağan dağılım (12); Lyapunov denklemi (13). §4.1: posterior (14), Teorem 1 (15), Teorem 2 (17).
- KNS: PL eşitsizliği (3); Teorem 1 (\(1/L\) adım, \((1-\mu/L)^k\)).
- GG §3.1 Teorem 3.4 (konveks, \(L\)-pürüzsüz, \(\gamma \le 1/L\): \(f(x_t) - \inf f \le \|x_0 - x^*\|^2/(2\gamma t)\)); Teorem 3.6 (güçlü konveks).
- WCP Algoritma 1 ve §3 KKT ispatı.
- GOY §2.1 doğrusal ölçekleme kuralı.

## Doğrulanmış formüller ve dikkat noktaları

### Gösterim eşlemesi (dikkat)
Kaynaklar farklı harf kullanır. Ders NOTES.md gösterimini (\(\eta\), \(B\), \(\mu\), \(L\)) kullanır ve eşlemeyi yazar:
- BV: güçlü konveklik \(m\), pürüzsüzlük \(M\), adım \(t\).
- BCN: adım \(\alpha_k\), güçlü konveklik \(c\), pürüzsüzlük \(L\). **BCN'deki \(\mu\) güçlü konveklik değildir**; (4.7a)'daki yeterli iniş sabitidir (yansız gradyanda \(\mu = \mu_G = 1\)).
- MHB: öğrenme oranı \(\epsilon\), batch \(S\), gürültü kovaryansı \(C = BB^\top\) (oradaki \(B\) batch değil, kovaryansın çarpanı). Kayıp örnek ortalamasıdır; posterior \(\propto \exp(-\tfrac N2 \theta^\top A\theta)\) (14).

### Ders 0009 — Konveks optimizasyon, dualite, KKT
- Birinci mertebe: \(f\) konveks ⇔ \(f(y) \ge f(x) + \nabla f(x)^\top(y-x)\) (BV (3.2)). İkinci mertebe: \(\nabla^2 f \succeq 0\) (BV §3.1.4); ters yön için alan konveks ve açık olmalı.
- Yerel = global: BV §4.2.2 çelişki ispatı.
- Dual fonksiyon \(g(\lambda,\nu) = \inf_x L(x,\lambda,\nu)\) afin fonksiyonların noktasal infimumudur, problem konveks olmasa da konkavdır (BV §5.1.2).
- Zayıf dualite \(d^\star \le p^\star\) her zaman; Slater: konveks problemde kesin olurlu nokta varsa güçlü dualite (BV §5.2.3). Afin eşitsizlikler için kesinlik gerekmez (BV (5.27)).
- KKT (BV (5.49)): durağanlık, birincil olurluk, ikincil olurluk \(\lambda \succeq 0\), tümleyen gevşeklik \(\lambda_i f_i(x) = 0\). Konveks problemde KKT yeterlidir; Slater altında gereklidir de.
- L2 topuna izdüşüm: \(\Pi(y) = y \min(1, \rho/\|y\|)\) — norm kırpma (Aşama 3, Ders 0019).
- Dual norm \(\|z\|_* = \sup\{z^\top x : \|x\| \le 1\}\) (BV §A.1.6); \(\ell_2\)'nin duali \(\ell_2\), \(\ell_1\)'in duali \(\ell_\infty\). \(\max_{\|\epsilon\|\le\rho} g^\top\epsilon = \rho\|g\|_*\); \(\ell_2\) için en iyi \(\epsilon = \rho g/\|g\|\) (SAM iç adımı, Aşama 3, Ders 0023).
- Simpleks izdüşümü (WCP Algoritma 1): \(u\) azalan sıralı; \(\rho = \max\{j : u_j + \frac1j(1 - \sum_{i\le j}u_i) > 0\}\); \(\lambda = \frac1\rho(1 - \sum_{i\le\rho}u_i)\); \(x_i = \max(y_i + \lambda, 0)\). **Dikkat:** WCP'de eşitlik çarpanı Lagrange'a eksi işaretle girer; derste işaret tutarlı seçilir ve \(\tau = -\lambda\) eşik biçimi (\(x_i = \max(y_i - \tau, 0)\)) de gösterilir. Karmaşıklık \(O(D\log D)\).
- Lojistik kayıp konveks: Hessian \(\frac1N X^\top S X\), \(S = \mathrm{diag}(p(1-p)) \succeq 0\).

### Ders 0010 — Gradyan inişi ve SGD dinamiği
- İniş önsavı: \(f(y) \le f(x) + \nabla f(x)^\top(y-x) + \frac L2\|y-x\|^2\) (BCN (4.3), BV (9.13)). \(\eta = 1/L\) ile \(f(x_{t+1}) \le f(x_t) - \frac1{2L}\|\nabla f(x_t)\|^2\).
- Konveks, \(L\)-pürüzsüz, \(\eta \le 1/L\): \(f(x_t) - f^* \le \|x_0 - x^*\|^2/(2\eta t)\) (GG Teorem 3.4).
- Güçlü konveks: \(\eta = 1/L\) ile \(f(x_t) - f^* \le (1 - \mu/L)^t (f(x_0) - f^*)\) (BV (9.18), \(c = 1 - m/M\); KNS Teorem 1 aynısını PL altında verir). Uzaklık için GG Teorem 3.6.
- Konveks olmayan: \(\min_{t<T}\|\nabla f(x_t)\|^2 \le 2L(f(x_0) - f^*)/T\) (iniş önsavını toplayarak).
- PL: \(\frac12\|\nabla f\|^2 \ge \mu(f - f^*)\) (KNS (3); BCN (4.12) güçlü konveklikten çıkan aynı eşitsizlik). Güçlü konveklik PL'yi gerektirir, tersi doğru değil (ör. \(f(x) = x^2 + 3\sin^2 x\) KNS'de PL ama konveks değil).
- SGD sabit adım, güçlü konveks (BCN Teorem 4.6): \(\mathbb E[F(w_k) - F^*] \le \frac{\bar\alpha L M}{2c\mu} + (1 - \bar\alpha c\mu)^{k-1}(\dots)\); sınır \(\bar\alpha\)'ya orantılı gürültü topu.
- Gürültü topu türetmesi (derste yapılır): \(f = \frac12 x^\top A x\), \(g = Ax + \xi\), \(\mathrm{Cov}(\xi) = C/B\). Ayrık güncelleme \(x_{t+1} = (I - \eta A)x_t - \eta\xi_t\); durağan kovaryans ayrık Lyapunov denklemi \(\Sigma = (I-\eta A)\Sigma(I-\eta A)^\top + \eta^2 C/B\). Tek boyutta tam çözüm \(\mathrm{Var} = \frac{\eta\sigma^2}{B\,a(2 - \eta a)}\); küçük \(\eta\)'da \(\approx \frac{\eta\sigma^2}{2aB}\). Sürekli yaklaşım \(A\Sigma + \Sigma A = \frac\eta B C\) (MHB (13)). **Dikkat:** MHB (13) küçük \(\eta\) yaklaşımıdır; kod karşılaştırmasında ayrık tam çözüm de verilir ve fark açıklanır.
- Robbins-Monro: klasik biçim \(\sum\eta_t = \infty\), \(\sum\eta_t^2 < \infty\) (BCN (4.19)). **Dikkat:** PML1 (8.61) farklı yazar: \(\eta_t \to 0\) ve \(\sum\eta_t^2/\sum\eta_t \to 0\). Derste iki biçim de verilir, klasik biçim esas alınır.
- Azalan adım: \(\alpha_k = \beta/(\gamma+k)\), \(\beta > 1/(c\mu)\) ile \(\mathbb E[F - F^*] \le \nu/(\gamma+k)\) (BCN Teorem 4.7).
- Gürültü ölçeği \(\eta/B\): MHB (13)'te \(\Sigma\) yalnız \(\epsilon/S\) oranına bağlıdır. Doğrusal ölçekleme (GOY §2.1): \(B\) \(k\) katına çıkınca \(\eta\) da \(k\) katına; büyük \(\eta\)'da \(\eta < 2/L\) kararlılık sınırı kuralı bozar.
- SVRG (PML1 (8.66); BCN §5.3.1): \(g_t = \nabla \ell_i(\theta_t) - \nabla \ell_i(\tilde\theta) + \nabla L(\tilde\theta)\), yansız.
- MHB Teorem 1: \(\epsilon^* = \frac{2S}{N}\frac{D}{\mathrm{Tr}(BB^\top)}\) (15). Teorem 2: \(H^* = \frac{2S}{N}(BB^\top)^{-1}\) (17). Varsayımlar: Gauss gürültü (CLT), sabit kovaryans, SDE yaklaşımı, minimum çevresinde ikinci dereceden kayıp.

### Ders 0011 — Lojistik regresyon projesi
- Ortalama lojistik kaybın Hessian'ı \(\frac1N X^\top S X \preceq \frac1{4N}X^\top X\) (\(p(1-p) \le 1/4\)), yani \(L \le \lambda_{max}(X^\top X)/(4N)\). Sabit terim varsa \(X\)'e birler sütunu eklenir ve \(L\) ona göre hesaplanır.
- **Dikkat (ıraksama eşiği):** \(2/L\) yalnız ikinci dereceden fonksiyonda kesin eşiktir. Lojistik kayıpta eğrilik \(L\) sınırından küçüktür (optimumda \(p(1-p) < 1/4\)); gerçek eşik \(2/\lambda_{max}(\nabla^2 f(w^*))\) civarındadır ve \(2/L\)'den büyük çıkabilir. Ölçülen eşik ve iki kuramsal değer birlikte raporlanır.
- **Dikkat (sklearn):** scikit-learn 1.8'de `penalty` parametresi kullanımdan kalktı (1.10'da silinecek); `penalty=None` uyarı verir. Kodda eşdeğeri `LogisticRegression(C=np.inf)` kullanılır ve derste müfredattaki `penalty=None` ile eşdeğerliği bir cümleyle yazılır (iki çağrı 1.9.1'de aynı katsayıyı verdi). Ayrılabilir veride çözüm sonsuza gider, bu yüzden veri örtüşen kümelerle üretilir. Karşılaştırmada `fit_intercept` ve ölçek aynı tutulur; `tol` küçük, `max_iter` büyük seçilir.
