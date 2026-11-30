# Ders 0013 — Sızıntılı ve temiz boru hattı: rapor

Veri: 17024 satır, 2336 müşteri, 540 gün. Model: HistGradientBoostingClassifier; arama bütçesi 12 aday × 5 kat, iki hatta aynı adaylar.

## Çıktı 1: doğrulama, test ve fark

| hat | doğrulama AUC | test AUC | AUC farkı | doğrulama log-kayıp | test log-kayıp | log-kayıp farkı |
|---|---|---|---|---|---|---|
| sızıntılı | 0.9592 | 0.6350 | 0.3242 | 0.2327 | 0.9620 | 0.7293 |
| temiz | 0.6663 | 0.6336 | 0.0327 | 0.6174 | 0.6658 | 0.0484 |
| sızıntılı, test öznitelikleri geriye dönük | 0.9592 | 0.9110 | 0.0482 | 0.2327 | 0.3589 | 0.1262 |

Sabit tahmin (geliştirme pozitif oranı) test log-kayıp: 0.7105.

## Çıktı 2: ablation (sabit hiperparametre: temiz hattın en iyisi)

- S1: rastgele karıştırmalı bölme
- S2: tüm veride ölçekleme + hedef kodlama
- S3: müşteri kimliği öznitelik
- S4: hedef sonrası öznitelik (hatirlatma)
- S5: geleceğe bakan ortalama (oran_gelecek)

| ayar | doğrulama AUC | test AUC | AUC farkı | doğrulama log-kayıp | test log-kayıp |
|---|---|---|---|---|---|
| temiz | 0.6663 | 0.6336 | 0.0327 | 0.6174 | 0.6658 |
| temiz + S1 | 0.6951 | 0.6336 | 0.0615 | 0.5855 | 0.6658 |
| temiz + S2 | 0.6698 | 0.6360 | 0.0338 | 0.6150 | 0.6645 |
| temiz + S3 | 0.6763 | 0.6454 | 0.0309 | 0.6101 | 0.6582 |
| temiz + S4 | 0.9256 | 0.6331 | 0.2925 | 0.3071 | 0.9875 |
| temiz + S5 | 0.6950 | 0.6378 | 0.0572 | 0.5657 | 0.6684 |
| sızıntılı (hepsi) | 0.9578 | 0.6310 | 0.3268 | 0.2459 | 0.9902 |
| sızıntılı - S1 | 0.9575 | 0.6310 | 0.3265 | 0.2402 | 0.9902 |
| sızıntılı - S2 | 0.9371 | 0.6326 | 0.3046 | 0.2859 | 0.9297 |
| sızıntılı - S3 | 0.9343 | 0.6203 | 0.3139 | 0.2902 | 0.9065 |
| sızıntılı - S4 | 0.8425 | 0.6447 | 0.1979 | 0.4555 | 0.6591 |
| sızıntılı - S5 | 0.9575 | 0.6396 | 0.3179 | 0.2465 | 1.0155 |

## Çıktı 3: öznitelik önemi

Sızıntılı model (rastgele %75 eğitim / %25 doğrulama):

| öznitelik | permütasyon AUC düşüşü | std | tek başına AUC |
|---|---|---|---|
| hatirlatma | 0.2342 | 0.0021 | 0.8996 |
| musteri_te | 0.0968 | 0.0056 | 0.7923 |
| x1 | 0.0073 | 0.0005 | 0.6257 |
| x2 | 0.0069 | 0.0007 | 0.6040 |
| x3 | 0.0037 | 0.0006 | 0.5149 |
| bolge_te | 0.0029 | 0.0007 | 0.5786 |
| oran_gelecek | 0.0015 | 0.0011 | 0.6270 |
| oran_gecmis | 0.0002 | 0.0003 | 0.5243 |
| x4 | 0.0000 | 0.0002 | 0.5089 |

Temiz model (son zaman bloğu):

| öznitelik | permütasyon AUC düşüşü | std |
|---|---|---|
| x1 | 0.0815 | 0.0113 |
| x3 | 0.0497 | 0.0030 |
| x2 | 0.0339 | 0.0058 |
| bolge | 0.0229 | 0.0052 |
| x4 | -0.0022 | 0.0011 |
| oran_gecmis | -0.0041 | 0.0023 |

## Çıktı 4: düşmanca doğrulama

| karşılaştırma | AUC |
|---|---|
| geliştirme - test, temiz öznitelikler | 0.9780 |
| geliştirme - test, sızıntılı öznitelikler (test üretim değeri) | 1.0000 |
| geliştirme - test, sızıntılı öznitelikler (test geriye dönük) | 1.0000 |
| geliştirme - test, temiz öznitelikler, oran_gecmis hariç | 0.6166 |
| rastgele bölme: eğitim - doğrulama, temiz öznitelikler | 0.5044 |
| zaman bölmesi: son blok dışı - son blok, temiz öznitelikler | 0.9886 |
| zaman bölmesi: son blok dışı - son blok, temiz öznitelikler, oran_gecmis hariç | 0.5619 |

Öznitelik başına:

| öznitelik | AUC (geliştirme - test üretim) |
|---|---|
| oran_gecmis | 0.9764 |
| oran_gelecek | 0.9723 |
| hatirlatma | 0.6893 |
| x1 | 0.6298 |
| x3 | 0.5045 |
| x2 | 0.4990 |
| bolge | 0.4981 |
| x4 | 0.4942 |

## Model bilgi sayfası (Kapoor ve Narayanan, §3.2)

- Tahmin görevi: işlem günü t'de, sonucu t+30 gün içinde belli olan ikili hedef y.
- Bilimsel iddia: model, geliştirme verisinden SONRAKİ dönemde ve YENİ müşterilerde çalışır.
- Test kümesi: günler [450, 540); geliştirme [0, 420); arada 30 günlük boşluk (etiket gecikmesi).

### [L1] Eğitim ve test temiz ayrılmış
- [L1.1] Test kümesi var ve yalnız bir kez, en sonda kullanıldı.
- [L1.2] Ölçekleme ve hedef kodlama Pipeline içinde; her katta yalnız eğitim katında uyduruluyor. Hedef kodlama çapraz uydurma (TargetEncoder) kullanıyor.
- [L1.3] Öznitelik seçimi verinin tamamına bakılarak yapılmadı; öznitelik listesi alan bilgisiyle önceden sabitlendi.
- [L1.4] Yinelenen satır yok.

### [L2] Her öznitelik meşru
- x1, x2, x3, x4, bolge: işlem anında bilinir.
- oran_gecmis: yalnız etiketi bilinen günlerden ([t-44, t-30)) hesaplanır.
- ÇIKARILDI: hatirlatma (hedeften sonra oluşur), oran_gelecek (gelecekteki etiketleri kullanır), müşteri kimliği (test müşterilerinin çoğu yeni).

### [L3] Test kümesi iddia edilen dağılımdan
- [L3.1] Test en son dönemdir; doğrulama ileri zincirli zaman katlarıyla, 30 günlük ambargoyla yapıldı.
- [L3.2] Grup farkındalıklı bölme: bir müşterinin satırları doğrulama ve eğitimin yalnız birinde; doğrulama bloğundaki müşterilerin satırları eğitimden çıkarıldı.
- [L3.3] Örnekleme yanlılığı: test dönemindeki bütün satırlar kullanıldı; seçim yapılmadı.
- Düşmanca doğrulama: temiz özniteliklerle geliştirme-test AUC = 0.9780 (kayma var; kaynağı x1; oran_gecmis'in payı zaman damgası etkisidir, çıkarınca 0.6166).
