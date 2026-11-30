# Aşama 2, Modül 2 — kaynak notu

Modül: Ağaçlar ve topluluk yöntemleri (Ders 0004-0009).
Araştırma: 2026-11-30. Metinler `asama-2/kaynaklar/metin/` altında (git'e girmez; "=== SAYFA n ===" PDF sayfasıdır).

## Kaynaklar

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| ESL | Hastie, Tibshirani, Friedman. The Elements of Statistical Learning, 2. baskı | https://hastie.su.domains/ElemStatLearn/ | esl.txt |
| XGB | Chen, Guestrin. XGBoost: A Scalable Tree Boosting System. KDD 2016 | https://arxiv.org/abs/1603.02754 | 1603.02754.txt |
| LGBM | Ke ve ark. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 2017 | https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree | lightgbm.txt |
| CB | Prokhorenkova ve ark. CatBoost: Unbiased Boosting with Categorical Features. NeurIPS 2018 | https://arxiv.org/abs/1706.09516 | 1706.09516.txt |
| SK | scikit-learn 1.9.1 belgesi (DecisionTreeRegressor, GradientBoosting*, RandomForest*, ExtraTrees*, permutation_importance, make_friedman1) | https://scikit-learn.org/stable/modules/ensemble.html | — |

Sayfa dönüşümü: ESL kitap sayfası = PDF sayfası − 19.

## Bölümler

- ESL §9.2 ağaç tabanlı yöntemler (s. 305): §9.2.2 regresyon ağacı, (9.12)-(9.13) en iyi bölme, bölge ortalaması; maliyet-karmaşıklık \(C_\alpha(T) = \sum_m N_mQ_m(T) + \alpha|T|\) (9.16), en zayıf bağ budaması (s. 308). §9.2.3 sınıflandırma ağacı: yanlış sınıflandırma, Gini, çapraz entropi (9.17) ve Şekil 9.3 (s. 309); §9.2.4 diğer konular (s. 310): kategorik öznitelikte \(2^{q-1}-1\) bölme ve ortalamaya göre sıralama, eksik değerde vekil bölme, ikili bölmenin nedeni, doğrusal birleşim bölmeleri, ağacın kararsızlığı (yüksek varyans).
- ESL §8.7 bagging (s. 282): (8.51) bagging kestirimi; (8.52) toplu kestiricinin kare hatayı artırmaması.
- ESL §15 rastgele orman (s. 587): (15.1) \(\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2\) (s. 588); Algoritma 15.1; §15.3.1 torba dışı örnekler (s. 592); §15.3.2 değişken önemi; §15.3.4 aşırı öğrenme; §15.4.1 varyans ve korelasyon (15.5)-(15.6) (s. 598).
- ESL §10.1 AdaBoost (Algoritma 10.1); §10.2-10.4 ileri aşamalı toplamsal model, üstel kayıp ve AdaBoost: (10.9)-(10.14) (s. 343-344); §10.10 gradyan boosting: (10.29) ağaç uydurma, (10.35) negatif gradyan, (10.36) doğru araması; Tablo 10.2 kayıp gradyanları; Algoritma 10.3 (s. 361); §10.11 ağaç boyu; §10.12 düzenlileştirme: büzülme (10.41), alt örnekleme (s. 364-365).
- XGB §2.1 düzenlileştirilmiş amaç (1)-(2) \(\Omega(f) = \gamma T + \frac12\lambda\|w\|^2\); §2.2 gradyan ağaç boosting: ikinci dereceden açılım (3), (4); en iyi yaprak ağırlığı (5); amaç değeri (6); bölme kazancı (7). §2.3 büzülme ve sütun alt örnekleme. §3.1 kesin açgözlü (Algoritma 1); §3.2 yaklaşık (Algoritma 2; global ve yerel öneri); §3.3 ağırlıklı kuantil eskizi (8)-(9); §3.4 seyrekliğe duyarlı bölme (Algoritma 3). §4.1 sütun blokları; §4.2 önbellek farkındalığı.
- LGBM §2.1 histogram tabanlı algoritma (Algoritma 1); §3 GOSS (Algoritma 2), Tanım 3.1 varyans kazancı, \((1-a)/b\) ağırlığı, Teorem 3.2; §4 EFB (Algoritma 3 açgözlü gruplama, Algoritma 4 dışlayan öznitelikleri birleştirme), Teorem 4.1 (NP-zor).
- CB §3 kategorik öznitelikler: (4) açgözlü hedef istatistiği ve hedef sızıntısı; (5) önsel \(p\) ve \(a\) ile genel biçim; §3.2 hedef istatistiği özellikleri (P1, P2); sıralı TS. §4 tahmin kayması (prediction shift), Teorem 1; §4.2 sıralı boosting (Algoritma 1); Algoritma 2 CatBoost'ta ağaç kurma (simetrik / oblivious ağaç).

## Doğrulanmış ayrıntılar ve dikkat noktaları

- Bootstrap: \(P(\text{örnek seçilmez}) = (1 - 1/N)^N \to e^{-1} \approx 0{,}368\).
- **Dikkat (XGBoost kazancı, doğrulandı):** XGB (7) kazancı \(\frac12[\cdot] - \gamma\) yazar. `get_dump(with_stats=True)` içindeki `gain` değeri ½ çarpanı olmadan \(\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G^2}{H+\lambda}\)'dır (xgboost 3.4.1'de elle hesapla 99,0018 = 99,0018). `leaf` değeri öğrenme oranıyla çarpılmıştır: \(\eta w^*\). `cover` = \(\sum h_i\). Karşılaştırmada `base_score` açıkça verilir (sürüm 2+ veriden kestirir).
- XGBoost log-kayıp: \(g = p - y\), \(h = p(1-p)\). `min_child_weight` = yaprakta en az \(\sum h_i\).
- XGB §3.3: amaç \(\sum_i \frac12 h_i(f_t(x_i) - (-g_i/h_i))^2 + \Omega + \text{sabit}\) yazılır; bu yüzden \(h_i\) ağırlıktır. **Dikkat:** makale §3.3 etiketi \(+g_i/h_i\) diye yazar (yazım hatası); doğrusu \(-g_i/h_i\). Ağırlık sonucu değişmez. Ayrıca xgboost `gamma` parametresi dökümdeki ½'siz kazançla karşılaştırılır (makaledeki \(\gamma\)'nın iki katı ölçek; Ders 0007'de denendi).
- sklearn `GradientBoostingRegressor`: varsayılan `criterion="friedman_mse"`; ilk tahmin ortalama; kare kayıpta yaprak değeri artık ortalaması. `GradientBoostingClassifier` log-kayıpta yaprak değeri Newton adımı \(\sum r_i/\sum p_i(1-p_i)\) (ESL Algoritma 10.3 ve sklearn kaynağı `_update_terminal_regions`).
- sklearn `DecisionTreeRegressor` eşit kazançta öznitelik sırasını rastgele karıştırır; `random_state` sabitlenir. Eşik iki komşu değerin orta noktasıdır.
- LightGBM: `num_leaves`, `max_bin` (varsayılan 255), `data_sample_strategy="goss"` (4.x'te GOSS bu parametreyle seçilir; `boosting="goss"` eski yazım). Derste kullanılan parametre adı kurulu sürümde denenerek doğrulanır.
- CatBoost: sıralı TS \(\hat x_k^i = \frac{\sum_{j<k,\, x_j^i = x_k^i} y_j + ap}{\sum_{j<k} 1 + a}\) (CB (5), \(D_k\) önceki örnekler).
- MDI önemi yüksek kardinaliteli özniteliğe yanlıdır; permütasyon önemi ilişkili özniteliklerde önemi böler/şişirir (SK "Permutation feature importance" sayfası).
- Rastgele orman olasılıkları uçlardan içeri sıkışır (ağaç ortalaması 0 ve 1'e nadiren ulaşır); kalibrasyon Ders 0012'de.
