# Aşama 1, Modül 1 — kaynak notu

Modül: Lineer cebir: türev, ayrışım ve sayısal hesap (Ders 0001-0005).
Araştırma: 2026-11-30. Kitap PDF'leri yazarların resmî sitesinden indirildi; metin `kaynaklar/metin/` altında (git'e girmez). HTML kaynaklar iç tarayıcıda okundu.

## Kaynaklar

| Kısa ad | Kaynak | Adres |
|---|---|---|
| MML | Deisenroth, Faisal, Ong. Mathematics for Machine Learning (taslak 2024-01-15) | https://mml-book.github.io/book/mml-book.pdf |
| MC | Petersen, Pedersen. The Matrix Cookbook (Kasım 2012 sürümü) | https://www2.compute.dtu.dk/pubdb/pubs/3274-full.html |
| VMLS | Boyd, Vandenberghe. Introduction to Applied Linear Algebra | https://web.stanford.edu/~boyd/vmls/ |
| HIG-FP | Higham. What Is Floating-Point Arithmetic? (2020) | https://nhigham.com/2020/05/04/what-is-floating-point-arithmetic/ |
| WP-LRA | Wikipedia: Low-rank approximation (Eckart–Young–Mirsky ispatları) | https://en.wikipedia.org/wiki/Low-rank_approximation |
| WP-PI | Wikipedia: Power iteration | https://en.wikipedia.org/wiki/Power_iteration |
| WP-KS | Wikipedia: Kahan summation algorithm | https://en.wikipedia.org/wiki/Kahan_summation_algorithm |
| WP-GS | Wikipedia: Gram–Schmidt process (sayısal kararlılık) | https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process |
| SK-PCA | scikit-learn 1.9.1 belgesi: `PCA` | https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html |

Ortam: `asama-1/.venv` — Python 3.12, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2.
`np.finfo(np.float32).eps = 1.1920929e-07` (2^-23), `np.finfo(np.float64).eps = 2.220446049250313e-16` (2^-52).

## Doğrulanmış formüller (kaynak ve denklem numarasıyla)

### Ders 0001 — Matris türevi
- MC (32): \(\partial X_{kl}/\partial X_{ij} = \delta_{ik}\delta_{lj}\); X'in yapısız olduğu varsayılır (simetrik değil). Simetrik X için MC §2.8 ayrı kural verir: derste bir cümleyle uyar.
- MC diferansiyel kuralları: (36) \(d\,\mathrm{Tr}(X) = \mathrm{Tr}(dX)\); (37) \(d(XY) = (dX)Y + X(dY)\); (38) Hadamard: \(d(X\circ Y) = dX\circ Y + X\circ dY\); (40) \(d(X^{-1}) = -X^{-1}(dX)X^{-1}\); (42) \(d\det X = \det X\,\mathrm{Tr}(X^{-1}dX)\); (43) \(d\ln\det X = \mathrm{Tr}(X^{-1}dX)\).
- MC iz özdeşlikleri: (14) \(\mathrm{Tr}(AB) = \mathrm{Tr}(BA)\); (16) \(\mathrm{Tr}(ABC) = \mathrm{Tr}(BCA) = \mathrm{Tr}(CAB)\).
- MC gradyanlar (sonuç X ile aynı şekilde): (49) ve (57) §2.1.4'te (determinant); (57) \(\partial \ln|\det X|/\partial X = X^{-\top}\); (49) \(\partial \det X/\partial X = \det(X) X^{-\top}\); (69) \(\partial x^\top a/\partial x = \partial a^\top x/\partial x = a\); (81) \(\partial x^\top B x/\partial x = (B + B^\top)x\); (84) W simetrikken \(\partial/\partial s\,(x-As)^\top W(x-As) = -2A^\top W(x-As)\) (W = I ile \(\|Ax-b\|^2\) gradyanı \(2A^\top(Ax-b)\)); (100) \(\partial\,\mathrm{Tr}(XA)/\partial X = A^\top\); (101) \(\partial\,\mathrm{Tr}(AXB)/\partial X = A^\top B^\top\).
- MC (520): \(\mathrm{vec}(AXB) = (B^\top \otimes A)\,\mathrm{vec}(X)\); vec sütunları alt alta dizer (MC §10.2.2).
- Düzen: MML §5.3 Remark (s. 150-151, kitap sayfası) payı satıra koyan düzeni (numerator layout) kullanır: \(f:\mathbb{R}^n\to\mathbb{R}^m\) için \(df/dx\) şekli \(m\times n\); skaler fonksiyonun gradyanı satır vektörüdür. MC skaler-matris türevlerini X ile aynı şekilde verir. Bu ders: gradyan parametreyle aynı şekildedir (\(\partial L/\partial X\) şekli = X şekli); Jacobian payı satıra koyar.

### Ders 0002 — Özayrışım, SVD
- MML Teorem 4.15 (Spectral Theorem, kitap s. 111): simetrik A için özvektörlerden dik birim taban vardır, özdeğerler gerçeldir; \(A = PDP^\top\).
- MML Teorem 4.22 (SVD Theorem, s. 119): \(A \in \mathbb{R}^{m\times n}\), rütbe \(r\); \(A = U\Sigma V^\top\).
- MML Teorem 4.24: spektral norm = \(\sigma_1\) (kitap ispatı alıştırmaya bırakır; derste ispat verilir).
- MML Teorem 4.25 (Eckart-Young, 1936), denklem (4.94): \(\hat A(k) = \sum_{i\le k}\sigma_i u_i v_i^\top = \arg\min_{\mathrm{rk}(B)=k}\|A-B\|_2\) ve \(\|A - \hat A(k)\|_2 = \sigma_{k+1}\). MML yalnız spektral normu verir.
- WP-LRA: Frobenius normda en iyi rütbe-k yaklaşımı da \(A_k\)'dir (Eckart–Young–Mirsky); Mirsky bunu bütün birimsel değişmez normlara genelleştirdi. Sayfa iki ispatı ayrı verir (spektral ve Frobenius); derste ikisi de verilir. Frobenius hata: \(\sqrt{\sum_{i>k}\sigma_i^2}\).
- Güç yinelemesi (WP-PI; MML §10.4 s. 334-335, denklem 10.52; §10.5 yüksek boyutta PCA): \(x_{k+1} = Sx_k/\|Sx_k\|\), başlangıç vektörünün baskın özvektör bileşeni sıfır olmamalı (\(c_1 \ne 0\)); \(|\lambda_1| > |\lambda_2|\) gerekir. Özdeğer tahmini Rayleigh bölümüyle yapılır.
- **Dikkat:** Özvektör hatası \(O(|\lambda_2/\lambda_1|^t)\) hızla küçülür. Simetrik matriste Rayleigh bölümüyle alınan özdeğerin hatası \(O(|\lambda_2/\lambda_1|^{2t})\)'dir (hata özvektör hatasının karesiyle orantılı). Müfredattaki \(|\lambda_2/\lambda_1|^t\) özvektör içindir; ders bu ayrımı açıkça yazar ve kodda ikisini ölçer.

### Ders 0003 — PCA
- MML (10.1) s. 318: \(S = \frac1N \sum_n x_n x_n^\top\), veri ortalaması 0. MML veriyi örnek başına sütun vektörü olarak yazar (\(x_n \in \mathbb{R}^D\)); müfredat satır düzeni kullanır: \(X_c \in \mathbb{R}^{N\times D}\), \(S = \frac1N X_c^\top X_c\). İkisi aynı matristir; ders bunu bir satırla gösterir.
- MML §10.2 en büyük varyans bakışı, §10.3 izdüşüm (yeniden kurma) bakışı; §10.4.1'de Eckart-Young bağı, denklem (10.50)-(10.51), kitap s. 334. MML s. 335 "rütbe N" der; merkezlenmiş veride üst sınır N−1'dir.
- MML §10.5 yüksek boyutta PCA (N < D, Gram matrisi hilesi); güç yinelemesi §10.4. VMLS sözde tersi yalnız tam rütbede tanımlar; SVD ile tanım MML §4.5 ve WP-LRA.
- **Dikkat (SK-PCA):** scikit-learn `explained_variance_` varyansı `n_samples - 1` serbestlik derecesiyle hesaplar: \(\sigma_i^2/(N-1)\). Ders \(\lambda_i = \sigma_i^2/N\) kullanır. Kodda karşılaştırma: `explained_variance_ * (N-1)/N` ya da yalnız `explained_variance_ratio_` (oran iki tanımda aynıdır).
- SK-PCA: bileşenler `components_` satırlarıdır; işaretleri kütüphanenin kuralına bağlıdır. Kod karşılaştırmadan önce her bileşenin işaretini hizalar (iç çarpım negatifse -1 ile çarp).
- SK-PCA `whiten=True`: çıktı birim varyanslıdır; beyazlatma formülü \(z = \Lambda^{-1/2}U^\top x\) (PCA) ve \(z = U\Lambda^{-1/2}U^\top x\) (ZCA).

### Ders 0004 — Kayan nokta, koşul sayısı, en küçük kareler
- **Dikkat (HIG-FP):** iki ayrı sabit vardır. Birim yuvarlama (unit roundoff) \(u = \tfrac12\beta^{1-t}\); makine epsilonu \(\epsilon_M = \beta^{1-t} = 2u\) (1 ile sonraki sayı arası). En yakına yuvarlamada \(\mathrm{fl}(x\circ y) = (x\circ y)(1+\delta)\), \(|\delta| \le u\). float32: \(u = 2^{-24} \approx 5{,}96\times10^{-8}\), \(\epsilon_M = 2^{-23}\); float64: \(u = 2^{-53} \approx 1{,}11\times10^{-16}\), \(\epsilon_M = 2^{-52}\). NumPy `finfo.eps` = \(\epsilon_M\). Müfredattaki "\(|\delta|\le\epsilon_{mach}\)" ifadesi derste \(|\delta|\le u = \epsilon_{mach}/2\) olarak düzeltilir ve fark açıkça anlatılır.
- WP-KS: Kahan toplamasının hatası \(|E_n| \le [2u + O(nu^2)]\sum|x_i|\) (Higham, Accuracy and Stability, 2. bs.); düz toplamada sınır \((n-1)u\sum|x_i|\) mertebesindedir. Göreli hata toplamanın koşul sayısı \(\sum|x_i|/|\sum x_i|\) ile büyür; Kahan kötü koşullu toplamı kurtaramaz.
- WP-GS: klasik Gram-Schmidt dikliği hızla yitirir, değiştirilmiş Gram-Schmidt (MGS) tam aritmetikte aynı sonucu verir ama hatası küçüktür. VMLS §5.4 (s. 97-102) algoritmayı ve "Modified Gram–Schmidt algorithm" notunu verir. Bilinen sınırlar (Björck): MGS'de diklik kaybı \(\approx u\,\kappa(A)\); CGS'de \(\approx u\,\kappa(A)^2\) (tam sütun rütbeli, yeterince iyi koşullu A için). Kod bunu ölçer: \(\|I - Q^\top Q\|\) ile \(\kappa\).
- VMLS §10.4 QR, §12.1-12.3 en küçük kareler ve QR ile çözüm (s. 225-232), §15.4 düzenlileştirilmiş uydurma.
- \(\kappa_2(A^\top A) = \kappa_2(A)^2\): \(A^\top A\)'nın özdeğerleri \(\sigma_i^2\). Ridge: \(A^\top A + \lambda I\) özdeğerleri \(\sigma_i^2+\lambda\) → \(\kappa = (\sigma_{max}^2+\lambda)/(\sigma_{min}^2+\lambda)\).
- Eksik belirli sistemde sıfırdan başlayan gradyan inişi: her adım \(A^\top(\cdot)\) ekler, yinelemeler \(A\)'nın satır uzayında kalır; satır uzayındaki tek çözüm en küçük normlu çözüm \(A^+b\)'dir. Adım \(0 < \eta < 2/\sigma_{max}^2\) (kayıp \(\tfrac12\|Ax-b\|^2\) için).
- `np.linalg.lstsq` SVD tabanlıdır (LAPACK gelsd); `rcond` varsayılanı makine epsilonu × max(M, N).

### Ders 0005 — Proje
- Güç yinelemesi \(A^\top A\) üzerinde: \(v \leftarrow A^\top A v/\|\cdot\|\), \(\sigma = \|Av\|\), \(u = Av/\sigma\). Yakınsama oranı \(A^\top A\) özdeğerleri cinsinden \((\sigma_2/\sigma_1)^2\) (vektör hatası adım başına). Müfredattaki "\(\sigma_{k+1}/\sigma_k\) oranına bağlılık" bu karenin altında gösterilir.
- \(\kappa(A^\top A) = \kappa(A)^2\) yüzünden küçük tekil değerler \(A^\top A\) üzerinden doğru bulunamaz: \(\sigma_i < \sqrt{u}\,\sigma_1\) olan bileşenler float64'te bile yanlış çıkar. Ders bunu not eder; görüntüde ilk 100 bileşen yeterince büyüktür (kodda denetlenir).
- PSNR: 8 bit görüntü için \(10\log_{10}(255^2/\mathrm{MSE})\); görüntü [0,1] ölçeğindeyse tepe 1.
- Sıkıştırma oranı: rütbe-k saklama \(k(m+n+1)\) sayı, ham görüntü \(mn\).

## Yazımda uyulacak gösterim
- `asama-3/NOTES.md`: \(\ln\), \(N\) örnek sayısı, \(C\) sınıf sayısı, \(L\) kayıp, \(\eta\) öğrenme oranı, \(\lambda\) ağırlık sönümü / ridge katsayısı.
- Bu modülde \(\lambda\) özdeğer anlamında da geçer: aynı derste ridge katsayısı geçerse ridge \(\lambda_{\text{r}}\) yazılır (yalnız 0004).
- vec işlemi sütun düzenlidir; NumPy'de `X.reshape(-1, order='F')`. Varsayılan `reshape` satır düzenlidir ve Kronecker özdeşliğini bozar: derste uyarı olarak yer alır.
