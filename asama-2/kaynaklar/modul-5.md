# Aşama 2, Modül 5 — kaynak notu

Modül: Olasılıksal grafik modeller, kümeleme ve gömme görselleştirme (Ders 0019-0022).
Araştırma: 2026-11-30. Metinler `asama-2/kaynaklar/metin/` altında (git'e girmez).

## Kaynaklar

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| PRML | Bishop. Pattern Recognition and Machine Learning (2006) | https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/ | prml.txt |
| PML1 | Murphy. Probabilistic Machine Learning: An Introduction | https://probml.github.io/pml-book/book1.html | asama-1/.../pml1.txt |
| ESL | Hastie, Tibshirani, Friedman. The Elements of Statistical Learning | https://hastie.su.domains/ElemStatLearn/ | esl.txt |
| TSNE | van der Maaten, Hinton. Visualizing Data using t-SNE. JMLR 9 (2008) | https://www.jmlr.org/papers/v9/vandermaaten08a.html | tsne2008.txt |
| UMAP | McInnes, Healy, Melville. UMAP: Uniform Manifold Approximation and Projection (2018) | https://arxiv.org/abs/1802.03426 | 1802.03426.txt |
| SK | scikit-learn 1.9.1 belgesi: KMeans, GaussianMixture, DBSCAN, AgglomerativeClustering, silhouette_score, TSNE | https://scikit-learn.org/stable/modules/clustering.html | — |

Sayfa dönüşümü: PRML kitap sayfası = PDF sayfası − 20.

## Bölümler

- PRML §8.1 Bayes ağları (çarpanlara ayırma (8.5)); §8.2 koşullu bağımsızlık: üç örnek çizge (kuyruk-kuyruğa, baş-kuyruğa, baş-başa) ve "açıklayıp götürme" yakıt göstergesi örneği (§8.2.1); §8.2.2 d-ayrılma; Markov örtüsü (Şekil 8.26). §8.3 Markov rastgele alanları: §8.3.2 çarpanlara ayırma, potansiyel ve \(Z\), Hammersley-Clifford; §8.3.4 yönlüden yönsüze dönüşüm (ahlâklama, moralization). §8.4 çıkarım: §8.4.1 zincirde çıkarım; §8.4.3 faktör grafikleri; §8.4.4 toplam-çarpım algoritması (8.66) ve sonrası; §8.4.5 en büyük-toplam (max-sum); §8.4.7 döngülü inanç yayılımı.
- PRML §13.2 gizli Markov modeli: §13.2.2 ileri-geri; §13.2.5 Viterbi.
- PRML §9.1 k-means: amaç \(J\) (9.1), E ve M adımları (9.2)-(9.4); §9.2 Gauss karışımı: sorumluluk (9.23), M adımı (9.24)-(9.26) (s. 435-439); tekillik sorunu (§9.2.1); §9.3.2 k-means ile ilişki; §9.4 genel EM: (9.70) \(\ln p(X|\theta) = \mathcal L(q,\theta) + \mathrm{KL}(q\|p)\), (9.71).
- PML1 §21 kümeleme (k-means, k-means++, hiyerarşik, karışım modeli); naif Bayes PML1 §9.3 (s. 332).
- ESL §14.3.12 hiyerarşik kümeleme ve bağlantı türleri; §14.3.6 k-means.
- TSNE §2 SNE: \(p_{j|i}\) (1), \(q_{j|i}\) (2), şaşkınlık tanımı ve \(\sigma_i\) için ikili arama; §3.1 simetrik SNE (3); §3.2 kalabalık sorunu; §3.3 Student-t, \(q_{ij}\) (4), gradyan (5) ve türetmesi Ek A; §3.4 eniyileme (erken abartma, momentum); §5 Barnes-Hut değil, rastgele yürüyüş sürümü (Barnes-Hut ayrı makale: van der Maaten 2014 — kaynakta yok; adı anılırsa "kaynak notunda yok" diye değil, yalnız fikir olarak verilir).
- UMAP §2-3 kuram ve hesap; çapraz entropi amacı; negatif örnekleme ve `n_neighbors`, `min_dist` (§4 civarı); t-SNE ile karşılaştırma.

## Doğrulanmış ayrıntılar ve dikkat noktaları

- d-ayrılma kuralı (PRML §8.2.2): bir yol, (a) üzerindeki baş-kuyruğa ya da kuyruk-kuyruğa düğüm koşul kümesindeyse, ya da (b) baş-başa düğüm ve onun hiçbir torunu koşul kümesinde değilse kapalıdır.
- t-SNE gradyanı (TSNE (5)): \(\frac{\partial C}{\partial y_i} = 4\sum_j (p_{ij} - q_{ij})(y_i - y_j)(1 + \|y_i - y_j\|^2)^{-1}\).
- **Dikkat (sklearn TSNE 1.9.1):** `n_iter` yok, `max_iter` var; `learning_rate="auto"` = \(\max(N/\text{early\_exaggeration}/4,\ 50)\); `init="pca"` varsayılan; son KL `kl_divergence_` özniteliğinde. Sıfırdan yazılan t-SNE ile karşılaştırmada `method="exact"` kullanılır ki Barnes-Hut farkı olmasın.
- sklearn `GaussianMixture.score(X)` örnek başına ortalama log-olabilirliktir; toplam için \(N\) ile çarpılır. `bic` \(= -2\ln L + k\ln N\). `reg_covar` köşegene eklenir (varsayılan 1e-6).
- k-means++ (Arthur, Vassilvitskii 2007): sonraki merkez \(D(x)^2\) ile orantılı olasılıkla seçilir; makale kaynak listesinde değildir, sklearn `KMeans(init="k-means++")` belgesi kaynak gösterilir.
- Kurulu: umap-learn 0.6.0 (numba 0.68.1). İlk çağrı derleme yüzünden yavaştır; tohum için `random_state` verilir (paralellik kapanır).
