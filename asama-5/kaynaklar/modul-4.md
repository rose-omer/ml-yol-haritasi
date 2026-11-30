# Aşama 5, Modül 4 — kaynak notu (Ders 0011-0013)
Ortak: `ortak.md`. Kaynak: SimCLR (2002.05709 §2.1 çerçeve, NT-Xent (1), artırma bileşimi §3), MoCo (1911.05722 §3.1 InfoNCE (1), §3.2 momentum güncellemesi (2), kuyruk), MAE (2111.06377 §3: maskeleme %75, asimetrik kodlayıcı-çözücü, yalnız maskeli yamalarda MSE), DINO (2104.14294 §3.1: öğrenci-öğretmen, merkezleme, keskinleştirme, çok kırpım; Algoritma 1), DINOv2 (2304.07193 §4-5: iBOT kaybı, KoLeo, veri düzenleme LVD-142M), DINOv3 (2508.10104: Gram tutturma (Gram anchoring), ölçek, yüksek çözünürlük).
## Dikkat
- NT-Xent'i elle küçük örnekte (2 çift, bilinen benzerlikler) hesapla, kodla karşılaştır.
- MAE `argsort` hilesi: gürültü → `ids_shuffle = argsort(noise)`, `ids_restore = argsort(ids_shuffle)`.
- DINOv2 ağırlıkları: `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')` ya da HF `facebook/dinov2-small`. DINOv3 HF'de erişim onayı istiyor olabilir; indirilemezse adım "çalıştırılmadı" diye işaretlenir, DINOv2 ile yapılır.
- "Kendi görüntülerin": `asama-4/veri/opencv/` örnekleri (fruits, messi5, baboon, building) kullanılır.
