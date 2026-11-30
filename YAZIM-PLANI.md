# Ders yazım planı (Aşama 1-9)

Durum 2026-11-30: Aşama 3'ün 6 modülü yazıldı ve denetlendi. Kalan: 8 aşama, 52 modül, 221 konu.

| Aşama | Modül | Konu | Proje dersi |
|---|---|---|---|
| 1 Matematik ve teori | 4 | 14 | 3 |
| 2 Klasik ML | 6 | 24 | 3 |
| 4 Klasik görü ve geometri | 7 | 32 | 3 |
| 5 Görü modelleri | 9 | 41 | 3 |
| 6 Üretken modeller ve 3B | 7 | 30 | 3 |
| 7 Transformer ve dil modelleri | 9 | 33 | 3 |
| 8 Dağıtım ve sistemler | 6 | 31 | 3 |
| 9 Araştırma ve yazarlık | 4 | 16 | 3 |

## Temel kurallar

- Birim modüldür: okur tek modül sayfası (`asama-N/modul-M.html`) ve tek Medium yazısı görür.
- Kaynak dosyası konudur: her konu `asama-N/lessons/NNNN-*.html` olarak yazılır. Modül sayfası `araclar/modul_sayfasi_uret.py` ile konulardan üretilir (Aşama 3 düzeni).
- Kapsam `asama-N/MUFREDAT.md` satırıdır. Kapsamdaki her madde derste yer alır; hiçbiri atlanmaz.
- Biçim Aşama 3 ile aynıdır: `assets/ders.css`, `assets/ders.js`, MathJax, SVG şekiller, sınav, elle sayısal örnek, çalışan kod. Terim ve simge: `asama-3/NOTES.md`.
- Sıra: Aşama 1 → 2 → 4 → 5 → 6 → 7 → 8 → 9; aşama içinde modül sırası. Bir modül bitmeden sonrakine geçilmez.
- Her ders önceki derslere ve önceki aşamalara dayanır; öbür aşamanın konusu yeniden anlatılmaz, gönderme yapılır.

## Bir modülün yolu (8 adım)

1. **Kaynak araştırma (ana model, iç tarayıcı).**
   - Konu başına birincil kaynak açılıp okunur: makalenin kendisi (arXiv HTML ya da PDF), ders kitabının ilgili bölümü, resmî belge (PyTorch, OpenCV, scikit-learn, ONNX, TensorRT…).
   - Her formül, tanım, sayı ve sürüm kaynağıyla eşlenir: adres, bölüm ya da denklem numarası.
   - 2024-2026 model ve sürüm adları resmî sayfadan doğrulanır; doğrulanamayan ad yazılmaz.
   - Çıktı: `asama-N/kaynaklar/modul-M.md` (konu başına: kaynak listesi, doğrulanmış formüller, dikkat edilecek ayrıntılar, kitap ve makale arasındaki gösterim farkları).
2. **Yazım (Opus alt ajanlar).** Konu başına bir ajan; girdi: müfredat satırı, kaynak notu, Aşama 3 örnek dersi, NOTES.md. Ajan yalnız kendi dosyasını yazar.
3. **Kod çalıştırma.** Her kod bloğu çalıştırılır; çıktı derse aynen konur. Sıfırdan yazılan yöntem kütüphane karşılığıyla sayısal karşılaştırılır.
4. **Bağımsız denetim (ayrı Opus ajanı).** Yazımı görmemiş ajan: kapsam maddelerini tek tek sayar, türetmeleri ve elle örnekleri yeniden hesaplar, kaynak notuyla karşılaştırır, bulguları listeler.
5. **Düzeltme.** Bulgular giderilir; gerekirse 4. adım yinelenir.
6. **Sayfa denetimi (iç tarayıcı).** Modül sayfası üretilir; MathJax hatası, bozuk SVG, sınav puanı, karanlık tema ve telefon genişliği denetlenir.
7. **Yayın.** `dizin_uret.py` ve portfolyo verisi (`dersler_ts_uret.py`) yeniden üretilir; commit ve push.
8. **Medium.** `donustur.py --modul N.M` → Gist'ler → içe aktarma (YAZI-PLANI.md'deki uzun yazı yöntemi) → taslak denetimi. Yayımlamayı Ömer yapar; günde en çok 5 yazı.

## Ortam ve kısıtlar

- Python ortamı aşama başına: `asama-N/.venv` (gerektiğinde `.venv-gpu`). Kurulacak paketler aşama başında listelenir ve onay alınır.
  - Aşama 2: scikit-learn, xgboost, lightgbm, catboost.
  - Aşama 4: opencv-python, kornia.
  - Aşama 5-6: torchvision, timm; gerekirse ultralytics, diffusers.
  - Aşama 7: transformers, tokenizers.
  - Aşama 8: onnx, onnxruntime, openvino; TensorRT ve GStreamer kurulumu ayrıca konuşulur.
- Bu makinede çalışmayan kod (Jetson, DeepStream, çoklu GPU): derste açıkça "bu makinede çalıştırılmadı" yazılır; API resmî belgeden doğrulanır.
- Bellek kapısı: ağır iş öncesi boş commit en az 8 GB; 5 GB altında iş durur. Tek GPU süreci.
- Portlar: 8000, 1984, 8554, 8555 yasak. Yerel sunucu 8220-8221 (launch.json).

## Takvim ve ölçü

- Hedef hız: oturum başına 1 modül (araştırma dahil). Büyük modül (6+ konu) iki oturum.
- Her modül bitince: README ve dersler sayfasında "yazıldı" işareti, kısa ilerleme raporu.
- Medium sırası yazım sırasını izler; Aşama 3'ün 3.3-3.6 yazıları önce gider.

## Bekleyen (Aşama 3)

- 3.1 ve 3.2 yayımı (hatırlatma 2026-12-01 16:30); sonra eski 5 yazı listeden kalkar.
- 3.3-3.6 Medium taslakları.
