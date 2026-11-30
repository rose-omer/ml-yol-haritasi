# Aşama 1, Modül 4 — kaynak notu

Modül: İstatistiksel öğrenme kuramı (Ders 0012-0014).
Araştırma: 2026-11-30. Kitap ve makale metinleri `kaynaklar/metin/` altında (git'e girmez; "=== SAYFA n ===" PDF sayfasıdır).
UML PDF'i yazarların sitesinden alınamadı (cs.huji.ac.il bağlantıyı reddediyor); 2020-11-08 Wayback kopyası kullanıldı (aynı dosya). Makale PDF'leri arXiv'den indirildi.

## Kaynaklar

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| UML | Shalev-Shwartz, Ben-David. Understanding Machine Learning (2014) | https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/ | uml.txt |
| ZHA | Zhang, Bengio, Hardt, Recht, Vinyals. Understanding Deep Learning Requires Rethinking Generalization (ICLR 2017) | https://arxiv.org/abs/1611.03530 | 1611.03530.txt |
| BEL | Belkin, Hsu, Ma, Mandal. Reconciling Modern Machine Learning Practice and the Bias-Variance Trade-off (PNAS 2019) | https://arxiv.org/abs/1812.11118 | 1812.11118.txt |
| NAK | Nakkiran ve ark. Deep Double Descent: Where Bigger Models and More Data Hurt (ICLR 2020) | https://arxiv.org/abs/1912.02292 | 1912.02292.txt |
| HMRT | Hastie, Montanari, Rosset, Tibshirani. Surprises in High-Dimensional Ridgeless Least Squares Interpolation (Ann. Statist. 2022) | https://arxiv.org/abs/1903.08560 | 1903.08560.txt |
| PML1 | Murphy. Probabilistic Machine Learning: An Introduction | https://probml.github.io/pml-book/book1.html | pml1.txt |

**Sayfa:** UML'nin bu sürümünde kitap sayfası = PDF sayfası (içindekiler PDF sayfasını verir).

**Gösterim (dikkat):** UML örnek sayısına \(m\), müfredat ve NOTES.md \(N\) der. Derste \(N\) kullanılır; atıfta "UML'de \(m\)" diye eşlenir.

## Bölümler ve doğrulanmış ifadeler

### Ders 0012 — PAC ve VC
- UML §2.1 istatistiksel öğrenme çerçevesi (s. 33); §2.2 ERM (s. 35); §2.3.1 sonlu sınıf, Sonuç 2.3 (s. 40-41): gerçekleştirilebilir durumda \(m \ge \log(|H|/\delta)/\epsilon\).
- UML Tanım 3.1 PAC (s. 43), Tanım 3.3 agnostik PAC (s. 46).
- UML Önsav 4.5 Hoeffding (s. 56): \(P[|\frac1m\sum\theta_i - \mu| > \epsilon] \le 2\exp(-2m\epsilon^2/(b-a)^2)\). İspat Ek B (Önsav B.6, s. 425).
- UML Sonuç 4.6 (s. 57): sonlu sınıf, kayıp \([0,1]\): \(m^{UC} \le \lceil\log(2|H|/\delta)/(2\epsilon^2)\rceil\); agnostik PAC \(m_H \le \lceil 2\log(2|H|/\delta)/\epsilon^2\rceil\). Eşdeğer sınır: olasılık \(\ge 1-\delta\) ile her \(h\) için \(|L_D(h) - L_S(h)| \le \sqrt{\ln(2|H|/\delta)/(2N)}\).
- UML §6.2 VC boyutu, Tanım 6.5 (s. 70); §6.3 örnekler: eşik (VC 1), aralık (VC 2), eksene hizalı dikdörtgen (VC 4) (s. 70-72); §6.3.5 VC ve parametre sayısı (s. 72; \(\sin(\theta x)\) tek parametre, sonsuz VC).
- UML Teorem 9.2 (s. 122): homojen yarı-uzay VC \(= d\); Teorem 9.3: homojen olmayan \(= d+1\).
- UML Tanım 6.9 büyüme fonksiyonu \(\tau_H(m)\) (s. 74); Önsav 6.10 Sauer-Shelah-Perles: \(\tau_H(m) \le \sum_{i=0}^d\binom mi\); \(m > d+1\) için \(\le (em/d)^d\).
- UML Teorem 6.8 temel teorem nicel sürüm (s. 72-73): \(C_1\frac{d + \log(1/\delta)}{\epsilon^2} \le m_H \le C_2\frac{d+\log(1/\delta)}{\epsilon^2}\) (agnostik). Bundan \(\epsilon \approx \sqrt{(d + \ln(1/\delta))/N}\).
- UML Teorem 6.11 (s. 75): \(|L_D(h) - L_S(h)| \le \frac{4 + \sqrt{\log\tau_H(2m)}}{\delta\sqrt{2m}}\). **Dikkat:** bu sınır \(\delta\)'ya \(1/\delta\) ile bağlıdır (ispat Markov eşitsizliği kullanır); \(\log(1/\delta)\) bağımlılığı Teorem 6.8'de. Sauer ile \(\log\tau_H(2N) \le d\ln(2eN/d)\), yani \(\sqrt{d\ln N/N}\) davranışı. Derste hangi sınırın yazıldığı açıkça belirtilir; sabitler uydurulmaz.
- UML §7.2 SRM, Teorem 7.4 ve (7.3) (s. 86-87): \(L_D(h) \le L_S(h) + \min_{n: h\in H_n}\epsilon_n(m, w(n)\delta)\).
- Boş sınır örneği: \(d\) yerine parametre sayısı \(P\) (ör. \(P = 10^7\)), \(N = 5\cdot10^4\) ile \(\sqrt{P\ln N/N} \gg 1\). **Dikkat:** derin ağın VC boyutu parametre sayısıyla aynı değildir (ReLU ağlarda \(O(PL\log P)\) mertebesi); örnek "kaba ölçü" diye sunulur.

### Ders 0013 — Rademacher ve interpolasyon
- UML Tanım 26.1 \(\epsilon\)-temsilci örnek (s. 375); Rademacher \(R(A) = \frac1m\mathbb E_\sigma[\sup_{a\in A}\sum\sigma_i a_i]\) (§26.1, s. 375-376); Önsav 26.2 (s. 376); Teorem 26.3 (s. 377); Önsav 26.4 McDiarmid (s. 378).
- UML Teorem 26.5 (s. 378): \(|\ell| \le c\) ise olasılık \(\ge 1-\delta\) ile her \(h\) için \(L_D(h) - L_S(h) \le 2R(\ell\circ H\circ S) + 4c\sqrt{2\ln(4/\delta)/m}\) (ampirik sürüm, madde 2); beklenen sürüm (madde 1) \(2\mathbb E R + c\sqrt{2\ln(2/\delta)/m}\).
- UML Önsav 26.9 büzülme (contraction) (s. 381); Önsav 26.10 (s. 382): \(R(H_2\circ S) \le \max_i\|x_i\|_2/\sqrt m\) (\(\|w\|\le1\)); ölçekle \(BR/\sqrt m\). İspat Cauchy-Schwarz ve Jensen, (26.15)-(26.17).
- UML Teorem 26.12 (s. 384): \(L_D(w) \le L_S(w) + \frac{2\rho BR}{\sqrt m} + c\sqrt{2\ln(2/\delta)/m}\).
- Marj: UML Teorem 26.13 (s. 384-385) ve 26.14; Teorem 15.4 (sert SVM, \((\gamma,\rho)\)-ayrılabilirlik). Sınır \(d\)'ye değil \(R\|w\|\)'ye (marjın tersine) bağlıdır.
- ZHA §2 etkin kapasite: gerçek etiket, rastgele etiket, karıştırılmış piksel, rastgele piksel, Gauss deneyleri (Şekil 1, CIFAR10). §3 düzenlileştirmenin rolü: Tablo 1 (CIFAR10), Tablo 2 (ImageNet, ekte) — veri artırma, ağırlık sönümü, dropout. §4 sonlu örnek ifade gücü, Teorem 1: \(2n+d\) ağırlıklı iki katmanlı ReLU ağı \(d\) boyutlu \(n\) örnekte her fonksiyonu temsil eder. §5 doğrusal modelde örtük düzenlileştirme (SGD en küçük normlu çözüme gider). Bulgu: rastgele etikette Rademacher karmaşıklığı ≈ 1 (en büyük), dolayısıyla sınır boş.
- BEL: interpolasyon eşiği ve çift iniş (Şekil 1); deneyler rastgele Fourier öznitelikleri (RFF) ve sıfır eğitim hatasında en küçük normlu çözüm.
- HMRT Teorem 1 ve (8): izotropik doğrusal model, \(\gamma = p/n\): \(\gamma < 1\) için risk \(\sigma^2\gamma/(1-\gamma)\); \(\gamma > 1\) için \(r^2(1 - 1/\gamma) + \sigma^2/(\gamma - 1)\). \(\gamma \to 1\)'de varyans patlar. Doğrusal olmayan (rastgele öznitelik) model: HMRT §8 ve Mei-Montanari (2019); ders ifadeyi nitel verir (eşikte tepe, \(\gamma\to\infty\)'da düşüş), formülü uydurmaz.
- Koşul sayısı bağı: en küçük normlu çözüm \(\hat\beta = X^+y\); gürültü katkısı \(\sum_i (u_i^\top\epsilon)^2/\sigma_i^2\); \(p \approx n\)'de \(\sigma_{min}\to 0\).

### Ders 0014 — Double descent projesi
- NAK: model-bazlı (§5), epoch-bazlı (§6), örnek-bazlı monoton olmama (§7, Şekil 11) çift iniş; etkin model karmaşıklığı EMC (§2, Tanım 1); "daha çok veri zarar verir" bölgesi §7'de. Etiket gürültüsü tepeyi büyütür.
- En küçük normlu çözüm: `np.linalg.pinv(Φ) @ y` ve `np.linalg.lstsq(Φ, y, rcond=None)`; ikisi \(p > N\)'de aynı en küçük normlu çözümü verir. Eşik \(p = N\).
- Ridge \(\lambda > 0\) tepeyi söndürür (HMRT §5 ve Teorem 5; Nakkiran, Venkat, Kakade, Ma 2020 "Optimal Regularization Can Mitigate Double Descent" — bu çalışma kaynak listesinde yok; adı anılırsa "kaynak notunda doğrulanmadı" denmez, hiç anılmaz).
- **Dikkat (bellek ve süre):** \(N \le 400\), \(p \le 10N = 4000\), 10 tohum; SVD/pinv \(400\times4000\) ucuzdur. Tarama ızgarası logaritmik ve eşik çevresinde sık seçilir.
