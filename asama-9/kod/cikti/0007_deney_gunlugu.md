# Deney günlüğü — 2026-12-01

## Soru
8x8 rakam sınıflandırmada tam modelin üç bileşeni (S: girdi standardizasyonu, G: gürültü artırması, C: L2 cezası) test doğruluğuna ayrı ayrı ne kadar katkı yapar?

## Yapılan
9 koşul x 5 lr x 5 tohum; her koşul 600 adım. Süre 42 sn.

## Beklenti ve sonuç
| Koşul | Beklenti | Δ test | Durum |
|---|---|---|---|
| eksi_G | en az 1.0 puan düşüş | -2.01 | tuttu |
| eksi_S | en az 0.5 puan düşüş | -0.16 | TUTMADI |
| eksi_C | en az 0.5 puan düşüş | -1.40 | tuttu |
| G_yerine_kaydirma | mutlak Δ < 0.5 | -1.04 | TUTMADI |
| sigma_0.05 | mutlak Δ < 0.5 | -1.36 | TUTMADI |
| sigma_0.30 | mutlak Δ < 0.5 | +0.24 | tuttu |
| eksi_G_eksi_C | — | -5.16 | — |
| temel | en az 2.0 puan düşüş | -0.40 | TUTMADI |

## Olumsuz sonuçlar (tutmayan beklentiler)
- eksi_S: beklenti en az 0.5 puan düşüş, gözlenen Δ -0.16
- G_yerine_kaydirma: beklenti mutlak Δ < 0.5, gözlenen Δ -1.04
- sigma_0.05: beklenti mutlak Δ < 0.5, gözlenen Δ -1.36
- temel: beklenti en az 2.0 puan düşüş, gözlenen Δ -0.40

## Sonraki adım
- G x C farkların farkı -1.75 puan: G ve C toplamsal değil; tek satırlık çıkarma yetmez.
- Test kümesi bu soru için kullanıldı; yeni soru yeni doğrulama ölçümüyle başlar.
