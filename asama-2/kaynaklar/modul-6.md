# Aşama 2, Modül 6 — kaynak notu

Modül: Tabular derin öğrenme karşılaştırması ve nedensellik (Ders 0023-0024).
Araştırma: 2026-11-30. Metinler `asama-2/kaynaklar/metin/` altında (git'e girmez).

## Kaynaklar

| Kısa ad | Kaynak | Adres | Metin |
|---|---|---|---|
| GOR | Gorishniy, Rubachev, Khrulkov, Babenko. Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021 | https://arxiv.org/abs/2106.11959 | 2106.11959.txt |
| GOR22 | Gorishniy, Rubachev, Babenko. On Embeddings for Numerical Features in Tabular Deep Learning. NeurIPS 2022 | https://arxiv.org/abs/2203.05556 | 2203.05556.txt |
| GRI | Grinsztajn, Oyallon, Varoquaux. Why Do Tree-Based Models Still Outperform Deep Learning on Tabular Data? NeurIPS 2022 | https://arxiv.org/abs/2207.08815 | 2207.08815.txt |
| TB | Tabular benchmark deposu (README ve analyses/random_search_utils.R; OpenML paket numaraları makalede 297-300, README'de 334-337 — depo esas) | https://github.com/LeoGrin/tabular-benchmark | — |
| WI | Hernán, Robins. Causal Inference: What If (19 Ağustos 2026 sürümü) | https://miguelhernan.org/whatifbook | whatif.txt |
| NEAL | Neal. Introduction to Causal Inference (ders notu, 17 Aralık 2020) | https://www.bradyneal.com/causal-inference-course | neal-causal.txt |

## Bölümler

- GOR §3 modeller: MLP, ResNet, FT-Transformer (öznitelik belirteçleyici + Transformer); §4 deney düzeni: veri kümeleri, ön işlem, ayar (Optuna, sabit bütçe), 15 tohum ortalaması; §5 sonuçlar: GBDT ile karşılaştırma, "evrensel üstün yok".
- GOR22: parçalı doğrusal kodlama (PLE) ve periyodik kodlama.
- GRI §3 kıyas protokolü (45 orta boy veri, ayar bütçesi, rastgele arama, normalize test skoru); §5 deneyler: §5.2 düzensiz hedef (pürüzsüzleştirme), §5.3 bilgisiz öznitelik ekleme/çıkarma, §5.4 döndürmeye değişmezlik (rastgele döndürme deneyi).
- WI Böl. 1 nedensel etki tanımı (1.1 bireysel, 1.2 ortalama, 1.5 nedensellik ve ilişki); Böl. 2 randomize deneyler (2.1), koşullu randomizasyon (2.2), standardizasyon (2.3), IPW (2.4); Böl. 3 gözlemsel çalışmalar: özdeşlenebilirlik koşulları (3.1), değiştirilebilirlik (3.2), pozitiflik (3.3), tutarlılık (3.4-3.5); Böl. 6 nedensel diyagramlar; Böl. 7 karıştırma ve arka kapı ölçütü (7.3); Böl. 8 seçim yanlılığı (çarpışan); Böl. 12 IP ağırlıklandırma; Böl. 13 standardizasyon ve parametrik g-formülü; Böl. 15 eğilim skoru.
- NEAL Böl. 1 Simpson paradoksu (§1.1, Tablo 1.1); NEAL (7.21) bölenleriyle (7.20)'ye eşdeğer değildir (Ders 0024'te not edildi); Böl. 2 potansiyel sonuçlar (§2.1-2.3: ITE, temel sorun, değiştirilebilirlik, pozitiflik, SUTVA, tutarlılık, ayarlama formülü); Böl. 3 çizgede ilişki akışı (zincir, çatal, çarpışan, d-ayrılma); Böl. 4 nedensel modeller (do-işlemi, arka kapı ayarlaması); Böl. 5 randomize deneyler; Böl. 7 kestirim (COM/G-hesaplama, eğilim skoru, IPW).

## Doğrulanmış ayrıntılar ve dikkat noktaları

- Ayarlama formülü (arka kapı kümesi \(W\)): \(\mathbb E[Y(t)] = \mathbb E_W\big[\mathbb E[Y \mid T=t, W]\big]\).
- IPW: \(\mathbb E[Y(1)] = \mathbb E\big[\frac{T\,Y}{e(W)}\big]\), \(e(W) = P(T=1\mid W)\); pozitiflik \(0 < e(W) < 1\) gerekir.
- Randomize deneyde \(T \perp (Y(0), Y(1))\) ⇒ \(\mathbb E[Y \mid T=1] - \mathbb E[Y\mid T=0] = \mathrm{ATE}\).
- **Dikkat (0023 ölçeği):** tek CPU, birkaç dakika. Torch CPU kuruldu (`torch 2.15.0+cpu`, asama-2 ortamı). MLP Aşama 3, Ders 0025'teki eğitim döngüsü biçiminde yazılır (dosya: asama-3/lessons/0025-module-dataloader-egitim-dongusu.html). Veri: sklearn içinden indirmesiz bir tabular veri (ör. `fetch_california_housing` indirme ister; indirme yoksa `make_classification`/`make_regression` ya da `load_*` veri kümeleri). İndirme gerekiyorsa derste belirtilir.
- GOR ve GRI'deki sayılar metinden alınır; tablo değeri uydurulmaz.
