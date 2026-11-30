# Müfredat yazım kuralları (bütün aşamalar)

Amaç: yol haritasının her aşaması için, Aşama 3'teki gibi ayrıntılı bir müfredat. Müfredat dersleri yazmaz; her dersin adını, dosya adını ve zorunlu kapsamını belirler. Dersler sonra bu kapsama göre yazılır, denetlenir ve Medium'a aktarılır.

## Okur

2-3 yıl deneyimli ML ve görüntü işleme mühendisi. Konu baştan anlatılır, ama derinlik lisansüstü düzeydedir. Hiçbir ayrıntı atlanmaz; her türetme ve her kod adımı derste yer alır.

## Kaynaklar (önce oku)

- `README.md`: yol haritası. Kendi aşamanın bölümü (Hedef, Ana kaynak, Konular, Kaynaklar, Okunacak makaleler, Uygulama projeleri, Medium yazı başlıkları). README'nin aşama tablosu ve "Aşama içinde nasıl ilerlenir" bölümü.
- `asama-3/MUFREDAT.md`: biçim örneği ve Aşama 3'ün kapsadığı konular.
- `asama-3/NOTES.md`: terim sözlüğü ve gösterim kuralları.

## Biçim (birebir uy)

```
# Aşama N müfredatı — <Aşama adı>

<K> ders, <M> modül. Her ders `lessons/` altında tek HTML dosyasıdır. "Kapsam" satırındaki her madde derste yer alır; hiçbiri atlanmaz.

## Modül 1 — <Modül adı>

### 0001-<dosya-adi>.html — <Ders başlığı>
Kapsam: <madde>; <madde>; …; <madde>. Kod: <derste yazılacak kod>.
```

- Ders numarası aşama içinde 0001'den başlar ve modüller boyunca artar.
- Dosya adı: küçük harf, ASCII, kelimeler tireyle, Türkçe karakter yok (ö→o, ş→s, ı→i, ğ→g, ü→u, ç→c), en çok 50 karakter.
- Ders başlığı: Türkçe, 3-8 kelime, konunun adı.
- Kapsam: noktalı virgülle ayrılmış maddeler; her madde somut ve denetlenebilir (ör. "Adam'da bias düzeltmesinin türetilmesi", "üç sınırlı örnekle mixup formülü"). "Genel bakış", "temeller" gibi belirsiz madde yazma. Ders başına 8-14 madde.
- "Kod:" kısmı: derste sıfırdan yazılacak kod ve neyi doğrulayacağı. Kod gerektirmeyen derste "Kod: yok" yaz.
- Ön koşul başka bir aşamadaysa Kapsam'ın başına yaz: "Ön koşul: Aşama 3, Ders 0015."
- Uygulama projeleri ayrı ders olur ("Proje: …" başlığıyla), modülün sonunda; kapsamında ölçülecek çıktı yazılı olur.

## İçerik kuralları

1. README'deki kendi aşamanın "Konular" listesinin HER maddesi en az bir derste işlenir. "Okunacak makaleler" listesinin her makalesi bir dersin kapsamında adıyla geçer. "Uygulama projeleri" ders olur.
2. Sıra: her ders yalnız önceki derslere ve önceki aşamalara dayanır. Modüller kolaydan zora değil, bağımlılık sırasıyla dizilir.
3. Bir ders tek konu anlatır; yaklaşık 60-90 dakikalık çalışma. Büyük konu iki derse bölünür.
4. Aşamalar arası sınır (çakışma yasak; gerekli ön bilgi tek cümleyle hatırlatılır ve öbür aşamaya gönderme yapılır):
   - Aşama 1: ML'e özgü matematik (matris türevi, SVD ve PCA, olasılık ve Bayes, MLE ve MAP, bilgi kuramı, konveks optimizasyon ve dualite, SGD kuramı, öğrenme kuramı). Gradyan inişinin uygulaması, eniyileyiciler, bias-variance ve double descent Aşama 3'te.
   - Aşama 2: klasik ML (doğrusal ve lojistik modeller, düzenlileştirme, çekirdek yöntemleri ve SVM, Gauss süreçleri, ağaçlar ve boosting, olasılıksal grafik modeller, kümeleme ve boyut indirgeme, değerlendirme ve kalibrasyon, veri sızıntısı, nedensellik girişi). Derin ağ yok.
   - Aşama 3: tamamlandı (asama-3/MUFREDAT.md). Sinir ağı temelleri, geri yayılım, eniyileyiciler, ilklendirme, normalizasyon, artık bağlantı, düzenlileştirme, veri artırma, kayıp yüzeyi, PyTorch, AMP, DDP, deney takibi. Bunları başka aşamada yeniden anlatma; gönderme yap.
   - Aşama 4: görüntü oluşumu, kamera, ISP, filtreleme, frekans, öznitelikler, kalibrasyon, epipolar geometri, stereo, optik akış, SfM ve SLAM. Klasik yöntemler ve bunların öğrenilmiş karşılıkları (SuperPoint, LightGlue, RAFT, DUSt3R/MASt3R/VGGT).
   - Aşama 5: evrişim katmanının ayrıntısı ve CNN mimarileri, ViT (öz-dikkat ViT için gereken kadar; derinleşme Aşama 7'de), tespit, bölütleme, takip, öz-denetimli öğrenme, açık sözlüklü tespit, video, poz, ReID, OCR, anomali, derinlik, etiketleme ve aktif öğrenme.
   - Aşama 6: VAE, GAN, flow, difüzyon, flow matching, DiT, damıtma, kontrol, video üretimi, NeRF, 3DGS, ileri beslemeli 3B.
   - Aşama 7: dikkat ve transformer'ın tamamı, tokenizasyon, konum kodlama, ön eğitim ve ince ayar, LoRA, çıkarım ve KV önbellek, RAG, ajanlar, görü-dil modelleri, yorumlanabilirlik girişi.
   - Aşama 8: sıkıştırma, ONNX, TensorRT, OpenVINO, profil çıkarma, CUDA temelleri, sunum, video hattı (GStreamer, FFmpeg, DeepStream, RTSP), kenar cihazlar, MLOps, izleme, ML sistem tasarımı. AMP ve DDP'nin temeli Aşama 3'te.
   - Aşama 9: makale okuma, yeniden üretme, deney tasarımı, konferans takibi, açık kaynak katkısı, Kaggle, teknik yazarlık ve Medium.
5. Güncellik: bugün Kasım 2026. 2024-2026 arası model ve yöntem adlarını (ör. yeni tespit, bölütleme, VLM, difüzyon modelleri) WebSearch ile doğrula; var olmayan ya da emin olmadığın adı yazma.
6. Dil: Türkçe; terimler `asama-3/NOTES.md` sözlüğüne göre; ilk geçişte gerekirse "Türkçe (English)".

## Çıktı

- Dosya: `asama-N/MUFREDAT.md` (yalnız bu dosya; başka dosya oluşturma).
- Dosyanın sonuna ayrı bir bölüm ekle: `## Kapsam eşlemesi` — README'deki her "Konular" maddesi → hangi ders(ler); her makale → hangi ders; her uygulama projesi → hangi ders. Eşlenmeyen madde kalmamalı.
