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
