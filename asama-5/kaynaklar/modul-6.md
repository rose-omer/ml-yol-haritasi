# Aşama 5, Modül 6 — kaynak notu (Ders 0022-0023)

Ortak: `ortak.md`. Kaynak: CLIP (2103.00020 §2.3 Şekil 3 sözde kod, simetrik çapraz entropi; §3.1.4 istem mühendisliği ve topluluk); SigLIP (2303.15343 §3 sigmoid kaybı, öğrenilir \(t\) ve \(b\)); Grounding DINO (2303.05499 §3: öznitelik birleştirme, dil yönlendirmeli sorgu seçimi, çapraz modlu çözücü); OWLv2 (2306.09683: kendi kendine eğitim, OWL-ST); YOLO-World (2401.17270: RepVL-PAN, bölge-metin kontrastif kayıp, yeniden parametreleştirme). Numaraları metinden doğrula.

## Dikkat
- SigLIP 2 (Tschannen ve ark. 2025) makalesi indirilmedi; ağırlık HF `google/siglip2-base-patch16-224`; adla anılır.
- Ağırlıklar: CLIP HF `openai/clip-vit-base-patch32`; Grounding DINO HF `IDEA-Research/grounding-dino-tiny`; OWLv2 HF `google/owlv2-base-patch16-ensemble`; YOLO-World Ultralytics `yolov8s-worldv2.pt`. Kurulu sürümde dene.
- "Kendi karelerin": `asama-4/veri/opencv/` görüntüleri ve `vtest.avi` kareleri; mAP için COCO val2017 alt kümesi (Modül 5 ile aynı; `asama-5/veri/coco/`).
