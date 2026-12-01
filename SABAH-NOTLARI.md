# Sabah notları

Gece boyunca kullanıcıya soru sormadan verilen kararlar ve sabaha kalan işler.

## Verilen kararlar (önerilen seçenek)
- UML, ESL, PRML, SMO raporu, Zhang kalibrasyon raporu, Szeliski: yazar siteleri erişilemedi (DNS, bot denetimi, 403, form) → aynı dosyanın Wayback kopyası kullanıldı.
- Szeliski 2. baskı ad-e-posta formu istiyor → kişisel veri girilmedi; serbest 1. baskı taslağı (2010-09-03) kullanıldı.
- scikit-learn 1.9.1'de `LogisticRegression(penalty=None)` kullanımdan kalktı → kodlarda `C=np.inf`.
- Ortamlar: `asama-2/.venv` (sklearn, xgboost, lightgbm, catboost, optuna, umap-learn, torch CPU), `asama-4/.venv` (OpenCV contrib, torch CPU, kornia, pycolmap).

## Sabaha kalan / kullanıcı kararı gereken
- Medium taslakları (3.3–3.6 ve yeni modüller): bu gece yapılmadı; ders yazımı öncelikli.

## Aşama 4 kararları
- Kamera yok → dersler OpenCV örnek görüntüleriyle (`asama-4/veri/opencv/`, git dışı) ve sentetik veriyle. "Kendi kameranda" adımları kod olarak verildi, "bu makinede çalıştırılmadı" işaretli.
- pip OpenCV 5.1.0 kurdu (4.x değil); kullanılan bütün API adları denendi.
- COLMAP komut satırı yerine `pycolmap 4.2.1`.
- ORB-SLAM3 Windows'ta derlenmedi → 0024/0025'te çalıştırılmadı; projede OpenCV görsel odometrisi ile karşılaştırma. Linux'ta çalıştırma sabaha/sonraya.
- SfM/SLAM verisi: TUM RGB-D fr1_xyz (`asama-4/veri/tum/`).
- MVTec AD `bottle` bağlantısı (mydrive.ch) 404 verdi; Ders 0040-0041'de anomalib'in kendi indiricisi denenecek, olmazsa başka açık veri.
- MOT17 (5,9 GB) `asama-5/veri/MOT17/` altına indi.

## Durum (1 Aralık 2026, gece sonu)
Haftalık kullanım limiti doldu (yenilenme: 4 Aralık 09:00). Çalışan bütün modül işleri yarıda kesildi.

### Yayında (denetimden geçti): 27 modül
- Aşama 1: 1.1-1.4 (tamam)
- Aşama 2: 2.1-2.6 (tamam)
- Aşama 4: 4.1-4.6 (4.7 kaldı)
- Aşama 5: 5.1-5.3
- Aşama 6: 6.1
- Aşama 7: 7.1-7.2
- Aşama 8: 8.1
- Aşama 9: 9.1-9.4 (tamam)
- Aşama 3 önceden tamamdı.

### Yarıda kalanlar (diskte taslak var, yayında değil, denetlenmedi)
| Modül | Durum |
|---|---|
| 4.7 (0029-0032) | yazım kesildi |
| 5.4 (0011-0013) | 0011, 0012 yazıldı; 0013 ve bütün denetimler kesildi |
| 5.5a (0014-0017) | 0017 yazıldı; diğerleri ve denetimler kesildi |
| 6.2 (0006-0009) | 0006-0008 yazıldı, denetlendi, düzeltildi; 0009 denetlendi ama düzeltmesi kesildi |
| 7.3 (0007-0008) | 0007 yazıldı; 0008 ve denetimler kesildi |
| 7.7 (0025-0027) | 0025 yazıldı; diğerleri kesildi |
| 7.8 (0028-0032) | yazım kesildi |
| 8.2 (0006-0011) | yazım kesildi |

### Başlanmayanlar
5.5b-5.9, 6.3-6.7, 7.4-7.6, 7.9, 8.3-8.6.

### Limit yenilenince sıra
1. Yarıda kalan modüllerin iş akışı aynı betikle `resumeFromRunId` ile sürdürülür (bitmiş ajanlar önbellekten gelir).
2. GPU sırası darboğazdı: aynı anda en çok 3-4 GPU'lu modül.
3. Kalan ~25 modül için tahmini bütçe: modül başına 1,5-4 M token (alt ajan).

### Bu gece eklenen araçlar
- `araclar/gpu_calistir.py`: tek GPU süreci kilidi (120 dk bekleme) + bellek kapısı.
- `araclar/modul_sayfasi_uret.py`: başka aşamaya ve kardeş derse giden yollar, srcset düzeltildi.
- `asama-3/assets/ders.css` ve `ders.js`: telefon taşması ve küçük formül kaydırma çubuğu düzeltmeleri.
