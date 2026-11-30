# Aşama 5, Modül 9 — kaynak notu (Ders 0035-0041)

Ortak: `ortak.md`. Kaynak: VideoMAE (2203.12602 §3: tüpcük gömme, %90 tüp maskeleme); V-JEPA 2 (2506.09985: gizil uzayda maske-kestirim, dikkatli yoklama); ViTPose (2204.12484 §3); RTMPose (2303.07399 §3: SimCC); DBNet (1911.08947 §3 türevlenebilir ikilileştirme); CRNN (1507.05717 §2.3 CTC); TrOCR (2109.10282); Depth Anything V2 (2406.09414); Depth Anything 3 (2511.10647); PatchCore (2106.08265 §3: yerel yama öznitelikleri, açgözlü çekirdek küme, skor); anomalib (2202.08341). Numaraları metinden doğrula.

## Dikkat
- CTC ileri algoritması: Graves ve ark. 2006 adla; `torch.nn.CTCLoss(blank=0)` ile karşılaştırma; log uzayında hesap.
- OKS: \(\exp(-d_i^2/(2s^2k_i^2))\) COCO anahtar nokta tanımı; \(k_i\) değerleri pycocotools'tan.
- Ölçek-kayma değişmez hizalama: \(\min_{s,t}\sum(s\hat d + t - d)^2\) kapalı çözüm (MiDaS kaybı; Depth Anything V2 metninde atfı bul).
- Ağırlıklar: VideoMAE HF `MCG-NJU/videomae-base-finetuned-kinetics`; V-JEPA 2 HF `facebook/vjepa2-vitl-fpc64-256`; ViTPose HF `usyd-community/vitpose-base-simple`; RTMPose `rtmlib` paketi (ONNX) ya da MMPose; Depth Anything V2 HF `depth-anything/Depth-Anything-V2-Small-hf`; Depth Anything 3 resmî depo/HF (kurulamazsa "bu makinede çalıştırılmadı"). Kurulu sürümde dene.
- PaddleOCR Windows + Python 3.12'de kurulamayabilir; kurulamazsa `easyocr` ya da TrOCR ile CER ölçülür ve raporlanır. Türkçe görüntüler kodla üretilir (PIL ile; ı, ş, ğ, ü, ö, ç içeren metin).
- MVTec AD `bottle` sınıfı: `asama-5/veri/bottle.tar.xz` (resmî mydrive.ch bağlantısı; lisans CC BY-NC-SA 4.0). anomalib kurulu değilse `pip install anomalib`; sürüm derste yazılır.
- Kendi klip/video: `asama-4/veri/opencv/vtest.avi`. "Bilinen uzaklık" için satranç tahtası görüntüleri (`left*.jpg`, kalibrasyon + bilinen kare boyu varsayımı) kullanılır; varsayım derste yazılır.
