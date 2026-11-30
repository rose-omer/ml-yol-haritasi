# Aşama 1, Modül 2 — kaynak notu

Modül: Olasılık, çıkarım ve bilgi kuramı (Ders 0006-0008).
Araştırma: 2026-11-30. Kitap metni `kaynaklar/metin/` altında (git'e girmez; "=== SAYFA n ===" PDF sayfasıdır, kitap sayfası değil). HTML kaynaklar iç tarayıcıda okundu.

## Kaynaklar

| Kısa ad | Kaynak | Adres |
|---|---|---|
| PML1 | Murphy. Probabilistic Machine Learning: An Introduction (çevrimiçi sürüm, 18 Nisan 2025) | https://probml.github.io/pml-book/book1.html |
| MML | Deisenroth, Faisal, Ong. Mathematics for Machine Learning (taslak 2024-01-15) | https://mml-book.github.io/book/mml-book.pdf |
| WP-MH | Wikipedia: Metropolis–Hastings algorithm (Formal derivation) | https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm |
| WP-VB | Wikipedia: Variational Bayesian methods (Mean field approximation) | https://en.wikipedia.org/wiki/Variational_Bayesian_methods |

Kitap bölümleri ve kitap sayfaları (içindekiler tablosundan):
- PML1 §6.1 Entropi (s. 207): 6.1.1 kesikli entropi, 6.1.2 çapraz entropi, 6.1.3 birleşik, 6.1.4 koşullu, 6.1.5 perplexity (s. 211), 6.1.6 sürekli (diferansiyel) entropi (s. 212).
- PML1 §6.2 KL (s. 213): 6.2.3 iki Gauss arasında KL (s. 214), 6.2.4 KL'nin negatif olmaması (s. 214), 6.2.5 KL ve MLE (s. 215), 6.2.6 ileri ve ters KL (s. 216).
- PML1 §6.3 karşılıklı bilgi (s. 217); 6.3.8 veri işleme eşitsizliği (s. 223).
- PML1 §4.2 MLE (s. 107): 4.2.2 gerekçe (KL bağı), 4.2.3 Bernoulli, 4.2.4 kategorik, 4.2.5 tek değişkenli Gauss, 4.2.6 çok değişkenli Gauss.
- PML1 §4.5 düzenlileştirme ve MAP (s. 120): 4.5.1 Bernoulli MAP, 4.5.3 ağırlık sönümü.
- PML1 §4.6 Bayes istatistiği (s. 129): 4.6.2 beta-binom (s. 130), 4.6.4 Gauss-Gauss (s. 141), 4.6.8 hesap sorunları (s. 151).
- PML1 §4.7 sıklıkçı istatistik (s. 154): 4.7.2 MLE'nin örnekleme dağılımının Gauss yaklaşımı ve Fisher bilgisi (s. 155), Cramér-Rao alt sınırı §4.7.6 içinde.
- PML1 §3.2.3 çok değişkenli Gauss'un marjinal ve koşulları, denklem (3.28); §7.3.2 Schur tümleyeni (s. 250); §7.3.5 koşulların türetmesi (s. 252).
- PML1 §10.5.1 Laplace yaklaşımı (s. 363), lojistik regresyon için.
- MML §6.5 Gauss dağılımı (s. 197), (6.65)-(6.67) koşullu, (6.68) marjinal Gauss; §6.6 eşleniklik (s. 205); §8.3 parametre kestirimi MLE ve MAP (s. 265); §9.3 Bayesçi doğrusal regresyon (s. 303).

## Doğrulanmış formüller ve dikkat noktaları

### Ders 0006 — Bilgi kuramı
- Entropi \(H(p) = -\sum p\ln p\); \(H \le \ln C\), eşitlik düzgün dağılımda.
- KL \(D_{KL}(p\|q) = \sum p\ln(p/q) \ge 0\) (Gibbs; Jensen ile, PML1 §6.2.4). Eşitlik yalnız \(p = q\).
- \(H(p,q) = H(p) + D_{KL}(p\|q)\); \(p\) sabitken çapraz entropiyi en küçültmek KL'yi en küçültür.
- \(I(X;Y) = D_{KL}(p(x,y)\|p(x)p(y)) = H(X) - H(X|Y) = H(X) + H(Y) - H(X,Y)\).
- Veri işleme eşitsizliği: \(X \to Y \to Z\) Markov zinciri ise \(I(X;Z) \le I(X;Y)\). Markov koşulu derste açıkça yazılır (PML1 §6.3.8).
- Gauss'un diferansiyel entropisi: \(h = \tfrac12\ln\big((2\pi e)^D\det\Sigma\big)\); tek değişkende \(\tfrac12\ln(2\pi e\sigma^2)\). \(\sigma^2 < 1/(2\pi e)\) için negatiftir.
- İki Gauss arasında KL (PML1 §6.2.3): \(D_{KL}(\mathcal N_0\|\mathcal N_1) = \tfrac12\big[\mathrm{tr}(\Sigma_1^{-1}\Sigma_0) + (\mu_1-\mu_0)^\top\Sigma_1^{-1}(\mu_1-\mu_0) - D + \ln\frac{\det\Sigma_1}{\det\Sigma_0}\big]\).
- **Dikkat (perplexity tabanı):** PML1 §6.1.5 perplexity'yi \(2^{H}\) diye tanımlar; orada \(H\) bit cinsindendir. Müfredat \(e^{H}\) yazar; \(H\) nat cinsinden. İki tanım aynı sayıyı verir: taban, entropinin birimine uymalı. Derste bu açıkça gösterilir.

### Ders 0007 — MLE ve MAP
- MLE ile ampirik dağılım arasındaki KL'yi en küçültmek aynıdır (PML1 §4.2.2, §6.2.5).
- Gauss varyansının MLE'si \(\frac1N\sum(x_n-\bar x)^2\); beklenen değeri \(\frac{N-1}{N}\sigma^2\) (yanlı); \(N-1\) ile bölmek yansızdır.
- Fisher bilgisi skorun kovaryansıdır (PML1 (4.220)): \(F(\theta) = \mathbb E[\nabla\ln p\,\nabla\ln p^\top]\). Düzenlilik koşulları (türev ile integralin yer değiştirmesi, destek \(\theta\)'ya bağlı değil) altında \(F = -\mathbb E[\nabla^2 \ln p]\). Koşul derste yazılır; düzgün dağılım \(U(0,\theta)\) karşı örnektir.
- Cramér-Rao (PML1 §4.7): yansız kestirici için \(\mathrm{Var}[\hat\theta] \ge 1/(N F(\theta))\) (tek gözlemin Fisher bilgisi \(F\), N i.i.d. gözlem). MLE asimptotik olarak sınıra ulaşır; asimptotik dağılım \(\mathcal N(\theta^*, (NF)^{-1})\) (PML1 (4.219)).
- MAP: \(\hat\theta = \arg\max\,[\ln p(D|\theta) + \ln p(\theta)]\).
  - Gauss olabilirlik (gürültü varyansı \(\sigma^2\)) ve önsel \(\mathcal N(0,\tau^2 I)\): \(\arg\min \|y - Xw\|^2 + \frac{\sigma^2}{\tau^2}\|w\|^2\), yani ridge \(\lambda = \sigma^2/\tau^2\).
  - Laplace önseli \(p(w_j) \propto e^{-|w_j|/b}\): \(\arg\min \|y-Xw\|^2 + \frac{2\sigma^2}{b}\|w\|_1\).
  - **Dikkat:** sabitler amacın ölçeğine bağlıdır (\(\tfrac12\) çarpanı, \(N\) ile bölme). Derste ölçek her seferinde yazılır.
- Bernoulli MAP, Beta(\(a,b\)) önseliyle: \(\hat\theta = \frac{k+a-1}{N+a+b-2}\) (PML1 §4.5.1). Sıfır sayımda MLE 0 verir, MAP vermez.
- MAP yeniden parametrelemede değişmez değildir: \(\phi = g(\theta)\) için yoğunluk \(p_\phi(\phi) = p_\theta(g^{-1}(\phi))\,|dg^{-1}/d\phi|\); Jacobian çarpanı kipi kaydırır. MLE değişmezdir (olabilirlik yoğunluk değil, Jacobian almaz).

### Ders 0008 — Bayes ve yaklaşık çıkarım
- Beta-Bernoulli: önsel Beta(\(a,b\)), \(k\) başarı / \(N\) deneme → posterior Beta(\(a+k, b+N-k\)) (PML1 §4.6.2). Posterior ortalama \(\frac{a+k}{a+b+N}\); posterior öngörü \(p(x=1|D) = \frac{a+k}{a+b+N}\).
- Koşullu Gauss (PML1 (3.28); MML (6.64)-(6.68); koşullu (6.65)-(6.67), marjinal (6.68)): \(\mu_{1|2} = \mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2)\), \(\Sigma_{1|2} = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}\) (Schur tümleyeni \(\Sigma/\Sigma_{22}\)) \(= \Lambda_{11}^{-1}\).
- Bayesçi doğrusal regresyon (MML §9.3): önsel \(\mathcal N(m_0, S_0)\), gürültü varyansı \(\sigma^2\): \(S_N^{-1} = S_0^{-1} + \sigma^{-2}\Phi^\top\Phi\), \(m_N = S_N(S_0^{-1}m_0 + \sigma^{-2}\Phi^\top y)\). Öngörü varyansı \(\phi_*^\top S_N\phi_* + \sigma^2\) (MML (9.58)-(9.59); (9.40) önsel öngörüdür). Ridge kapalı biçimi MML (9.31).
- Sonsal ortalaması da yeniden parametrelemede değişir (\(\mathbb E[g(\theta)] \ne g(\mathbb E[\theta])\)); kantiller (medyan dahil) monoton \(g\) altında değişmez.
- Laplace yaklaşımı: \(\ln p(D) \approx \ln p(D|\theta^*) + \ln p(\theta^*) + \frac d2\ln 2\pi - \frac12\ln\det H\), \(H = -\nabla^2\ln p(D,\theta)|_{\theta^*}\) (PML1 §10.5.1). Düz minimum = küçük \(\det H\) = büyük kanıt.
- Önem örneklemesi: \(\mathbb E_p[f] \approx \frac1S\sum f(x_s)p(x_s)/q(x_s)\), \(x_s\sim q\). Öz-normalize sürüm (yalnız normalize edilmemiş \(p\) biliniyorsa) yanlıdır ama tutarlıdır. \(q\)'nun kuyruğu \(p\)'den ince ise varyans sonsuz olabilir.
- Metropolis-Hastings (WP-MH): kabul olasılığı \(\alpha = \min\big(1, \frac{\tilde p(x')q(x|x')}{\tilde p(x)q(x'|x)}\big)\). Ayrıntılı denge \(\pi(x)P(x'|x) = \pi(x')P(x|x')\) durağanlık için yeterli, gerekli değil; tekillik için ergodiklik (indirgenemezlik, periyotsuzluk, pozitif tekrarlılık) gerekir. Derste ayrıntılı dengenin \(\pi\)'yi durağan kıldığı ispatlanır.
- ELBO: \(\ln p(x) = \mathcal L(q) + D_{KL}(q(z)\|p(z|x))\), \(\mathcal L(q) = \mathbb E_q[\ln p(x,z) - \ln q(z)]\). Jensen ile alt sınır; KL ile ayrıştırma eşitliği.
- İleri ve ters KL (PML1 §6.2.6, Şekil 6.3): \(D_{KL}(q\|p)\) en küçültmesi sıfıra zorlayan / kip arayan (zero-forcing, mode-seeking); \(D_{KL}(p\|q)\) kütle kaplayan (zero-avoiding, mass-covering).
- Ortalama alan (WP-VB): \(q(z) = \prod_j q_j(z_j)\); en iyi etmen \(\ln q_j^*(z_j) = \mathbb E_{q_{-j}}[\ln p(x,z)] + \text{sabit}\); koordinat yükselişi (CAVI) bu güncellemeyi sırayla uygular, ELBO her adımda azalmaz.

## Gösterim
- `asama-3/NOTES.md`: \(\ln\), \(N\) örnek, \(C\) sınıf, \(\theta\) parametre.
- Önsel hiperparametreleri: Beta için \(a, b\); Gauss önsel varyansı \(\tau^2\); gürültü varyansı \(\sigma^2\). Ridge katsayısı \(\lambda\).
- Kodlar NumPy ve SciPy (`scipy.stats`, `scipy.special`) ile; kapalı biçim ile Monte Carlo karşılaştırmasında tohum sabit, örnek sayısı ve standart hata yazılır.
