# Aşama 2, Modül 3 — kaynak notu

Modül: Değerlendirme, kalibrasyon ve veri sızıntısı (Ders 0010-0014).
Araştırma: 2026-11-30. Metinler `asama-2/kaynaklar/metin/` ve `asama-1/kaynaklar/metin/` altında (git'e girmez).

## Kaynaklar

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| PML1 | Murphy. Probabilistic Machine Learning: An Introduction | https://probml.github.io/pml-book/book1.html | asama-1/.../pml1.txt |
| ESL | Hastie, Tibshirani, Friedman. The Elements of Statistical Learning, 2. baskı | https://hastie.su.domains/ElemStatLearn/ | esl.txt |
| GR | Gneiting, Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation. JASA 2007 | https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf | gneiting2007.txt |
| GUO | Guo, Pleiss, Sun, Weinberger. On Calibration of Modern Neural Networks. ICML 2017 | https://arxiv.org/abs/1706.04599 | 1706.04599.txt |
| NMC | Niculescu-Mizil, Caruana. Predicting Good Probabilities With Supervised Learning. ICML 2005 | https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf | niculescu2005.txt |
| KN | Kapoor, Narayanan. Leakage and the Reproducibility Crisis in ML-based Science. Patterns 2023 | https://arxiv.org/abs/2207.07048 | 2207.07048.txt |
| WP-BS | Wikipedia: Brier score (Decompositions) — Murphy (1973) ayrıştırması | https://en.wikipedia.org/wiki/Brier_score | — |
| SK | scikit-learn 1.9.1 belgesi: Model evaluation, Cross-validation, Probability calibration, TimeSeriesSplit, GroupKFold, StratifiedKFold | https://scikit-learn.org/stable/modules/model_evaluation.html | — |

## Bölümler

- PML1 §5.1.2 sınıflandırma ve maliyet matrisi (s. 169); §5.1.3 ROC (s. 171); §5.1.4 PR eğrisi ve AP (s. 174); §5.1.6 olasılıksal tahmin, uygun skor kuralı ve Brier skoru (s. 177-179).
- ESL §7.10 çapraz doğrulama (s. 241); §7.10.2 "The Wrong and Right Way to Do Cross-validation" (öznitelik seçimi sızıntısı, s. 245); §7.10.3 (s. 247).
- GR Teorem 1 (uygunluk karakterizasyonu); (10) ve sonrası: kuadratik (Brier) skor; logaritmik skor.
- GUO §2 tanımlar: (1) mükemmel kalibrasyon; (2)-(3) acc, conf ve ECE; (5) MCE; (6) NLL. §3 aşırı güven: derinlik, genişlik, BatchNorm, ağırlık sönümü (Şekil 2), NLL ile aşırı öğrenme. §4.1 ikili: histogram binning, isotonic, BBQ, Platt (7); §4.2 çok sınıflı: matris ve vektör ölçekleme, sıcaklık ölçeklemesi (9). Sıcaklık doğruluğu değiştirmez (§4.2).
- NMC: maksimum marjlı yöntemler ve boosting olasılıkları sigmoid biçimde çarpıtır; rastgele orman ve bagging olasılıkları uçlardan içe çekilir; Platt ve isotonic karşılaştırması; isotonic az veride aşırı öğrenir.
- KN Tablo 1 sızıntı sınıflandırması: [L1.1] test kümesi yok, [L1.2] eğitim+testte ön işlem, [L1.3] eğitim+testte öznitelik seçimi, [L1.4] yinelenen örnek; [L2] meşru olmayan öznitelik; [L3.1] zaman sızıntısı, [L3.2] eğitim-test bağımsız değil, [L3.3] örnekleme yanlılığı. Model bilgi sayfası (model info sheet) önerisi ve iç savaş tahmini örnek çalışması.

## Doğrulanmış formüller ve dikkat noktaları

- AUC = \(P(s^+ > s^-) + \frac12 P(s^+ = s^-)\) (bağlarda ½); Mann-Whitney \(U/(n_+n_-)\).
- Maliyet eşiği: \(p\,c_{FN} > (1-p)c_{FP}\) ⇔ \(p > c_{FP}/(c_{FP}+c_{FN})\) (doğru kararların maliyeti 0).
- **Dikkat (Brier ölçeği):** ikili Brier \(\frac1N\sum(f_i - o_i)^2\) (sklearn `brier_score_loss`). WP-BS'deki vektör (iki sınıflı) biçim bunun iki katıdır. Derste ikili biçim kullanılır, fark yazılır.
- Murphy ayrıştırması (WP-BS): \(BS = \underbrace{\frac1N\sum_k n_k(f_k - \bar o_k)^2}_{REL} - \underbrace{\frac1N\sum_k n_k(\bar o_k - \bar o)^2}_{RES} + \underbrace{\bar o(1-\bar o)}_{UNC}\). Yalnız tahminler \(K\) kesikli değer aldığında tam eşitliktir; sürekli tahmin kutulanırsa kutu içi varyans terimi kalır.
- Log-kayıp ve Brier'in uygunluğu: beklenen skor \(q\)'ya göre \(q = p\)'de en küçüktür (log: Gibbs eşitsizliği, KL ≥ 0; Brier: \(\mathbb E[(q - Y)^2] = (q-p)^2 + p(1-p)\)).
- GUO ECE \(= \sum_m \frac{|B_m|}{n}|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)|\) (3); kutu: \(M = 15\) eşit genişlik (GUO deneyleri).
- Sıcaklık: \(T > 0\) için \(\arg\max_k z_k/T = \arg\max_k z_k\); doğruluk değişmez. İkili durumda \(\sigma(z/T)\) monoton olduğundan AUC değişmez. Platt \(\sigma(az + b)\), \(a > 0\) ise AUC değişmez. Isotonic adım fonksiyonu bağ üretir; AUC biraz değişebilir.
- sklearn `CalibratedClassifierCV(method="isotonic", cv=...)`; 1.9.1'de `cv="prefit"` kaldırıldı (hata verir; denendi). Önceden eğitilmiş model için `CalibratedClassifierCV(FrozenEstimator(model), method=...)` kullanılır (`from sklearn.frozen import FrozenEstimator`; denendi).
- `TimeSeriesSplit(gap=...)` ambargo için boşluk bırakır. Arındırma (purging) sklearn'de yoktur; elle yazılır.
- Nested CV: iç döngü hiperparametre, dış döngü başarım tahmini (SK "Nested versus non-nested cross-validation" örneği).
