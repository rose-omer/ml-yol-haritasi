# Tek yazı planı — Aşama 3: Derin öğrenme çekirdeği

Karar (2026-12-02, Ömer): Aşama 3 için tek Medium yazısı. Bütün aşamayı baştan sona, kesintisiz anlatır. Eski parça ve modül yazıları kaldırılır.

## Biçim
- Başlık: `Derin Öğrenme 3 — Derin öğrenme çekirdeği: nörondan çok GPU'lu eğitime`
- Künye: `Derin Öğrenme Türkçe · Aşama 3 · Okuma süresi: yaklaşık 60 dk`
- Hedef uzunluk: 11-13 bin kelime (yaklaşık 60 dk). Bölüm başına 1.700-2.200 kelime.
- Tek hikâye: her bölüm bir öncekinin bıraktığı soruyla açılır ve bir sonrakinin sorusuyla kapanır. "Konu", "Önce hatırla", sınav, alıştırma yok.
- Okur: 2-3 yıl deneyimli mühendis. Ton: düz, kısa cümle, etken çatı, Türkçe terim + ilk geçişte İngilizcesi parantezde.
- Her dersten yazıya giren: ana fikir, en önemli türetmenin özü (2-6 adım), bir sayısal sonuç (dersin kod çıktısından, birebir), bir pratik kural. Ders sitesi derinliği taşır: her bölümün sonunda o modülün site bağlantısı.
- Formül: Medium'da LaTeX yok. Satır içi Unicode (η, θₜ, ∂L/∂W, ‖g‖, Σ, √, ℝᵐˣⁿ). Ayrı satır formül kendi paragrafında, ortalanmış düz Unicode; çok karmaşıksa `<code>` içinde ASCII.
- Kod: yalnız kısa, öğretici parçalar (en çok 15 satır), dersteki koddan birebir. Bölüm başına en çok 2 kod bloğu.
- Tablo: Medium'da yok. Yalnız karşılaştırma gereken yerde; düz metin listesine çevir.
- Görsel: yok (ilk sürüm). Görsel yerine kısa sayısal örnek.
- Ondalık virgül. Sayılar yalnız ders metninden ya da `kod/cikti/` dosyalarından; yeni iddia ve uydurma sayı yok.

## Bölümler
| # | Bölüm başlığı (H2) | Dersler | Site |
|---|---|---|---|
| 1 | Yapı taşları: nöron, aktivasyon, kayıp, zincir kuralı | 0001-0004 | asama-3/modul-1.html |
| 2 | Geri yayılım: autograd'ı sıfırdan yazmak | 0005-0008 | modul-2.html |
| 3 | Optimizasyon: SGD'den AdamW'ye | 0009-0013 | modul-3.html |
| 4 | Eğitimi kararlı kılmak | 0014-0019 | modul-4.html |
| 5 | Genelleme | 0020-0023 | modul-5.html |
| 6 | PyTorch ve eğitim pratiği | 0024-0030 | modul-6.html |

Site kökü: https://rose-omer.github.io/ml-yol-haritasi/

## Giriş ve kapanış (ana model yazar)
- Giriş (250-350 kelime): yazının amacı, okur, nasıl okunur, kod deposu.
- Kapanış (250-350 kelime): 30 dersin tek paragraf özeti, sonraki aşama (4: görüntü işleme ve geometrik görü), depo ve yorum çağrısı.

## İş bölümü
- 6 yazar ajan paralel; her biri bir bölüm → `bolum-N.md`.
- Ana model: giriş, kapanış, birleştirme → `yazi.md`, `yazi.html`.
- Bağımsız denetçi: sayılar, formüller, bölüm geçişleri; dersle karşılaştırma.
