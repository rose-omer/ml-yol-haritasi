# Aşama 4, Modül 6-7 — kaynak notu (Ders 0026-0032)

Ortak kaynak tablosu ve "kamera yok" kuralı: `ortak.md`. Makale metinleri: SP (1712.07629), SG (1911.11763), LG (2306.13643), RAFT (2003.12039), DUST3R (2312.14132), MAST3R (2406.09756), VGGT (2503.11651). Bölüm ve denklem numaralarını metinden doğrula.

## Ortam (GPU)
- `C:/iyex/githup/ml-yol-haritasi/asama-4/.venv-gpu/Scripts/python.exe`: torch 2.15.0+cu132, kornia 0.9.2, OpenCV 5.1.0, roma, einops, trimesh; `lightglue` (resmî cvg/LightGlue deposundan, düzenlenebilir kurulum), `vggt` (facebookresearch/vggt, `--no-deps`).
- Resmî depolar `asama-4/veri/repolar/` altında: `LightGlue`, `mast3r` (içinde `dust3r` alt modülü), `vggt`. DUSt3R/MASt3R'ı çalıştırmak için `sys.path`'e depo klasörü eklenir; eksik paket (ör. `gradio` gerekmez) çıkarsa aynı ortama kurulur, sürüm derste yazılır.
- Ağırlıklar (yalnız resmî HF depoları; ilk çalıştırmada iner): `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`, `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`, `facebook/VGGT-1B`; LightGlue/SuperPoint ağırlıkları paketin kendi GitHub sürümlerinden; torchvision `raft_small`.
- GPU kuralı: her GPU betiği `C:/iyex/githup/ml-yol-haritasi/araclar/gpu_calistir.py` ile; tepe bellek 6 GB altında (VGGT'de kare sayısı ve çözünürlük düşürülür, bf16/fp16; sığmazsa kare sayısı azaltılır ve derste yazılır).
- Lisans: SuperPoint ağırlıkları ve DUSt3R/MASt3R ticari olmayan lisanslı; VGGT-1B lisansı model kartından okunur. Derste bir satırla yazılır.

## Veri
- Görüntü çiftleri: `asama-4/veri/opencv/` (graf1/graf3 gerçek homografi çifti, box/box_in_scene, building) ve rastgele homografi + ışık değişimiyle üretilen çiftler.
- Video: TUM RGB-D `asama-4/veri/tum/rgbd_dataset_freiburg1_xyz/` (yer gerçeği yörüngesi `groundtruth.txt`); 20 karelik alt küme VGGT ve DUSt3R için.

## Dikkat
- SuperPoint dedektörü: 65 kanal (8×8 hücre + "nokta yok"), depth-to-space; tanımlayıcı 256 boyut.
- Sinkhorn: log uzayında; dustbin satırı/sütunu (SG §3.2).
- LightGlue uyarlamalı derinlik/genişlik: `depth_confidence`, `width_confidence` (−1 kapatır); paket belgesinden doğrula.
- RAFT dizi kaybı \(\sum_i \gamma^{N-i}\|f_{gt} - f_i\|_1\), \(\gamma = 0{,}8\) (RAFT §3.4).
- DUSt3R güven ağırlıklı kayıp \(\sum C\,\ell_{regr} - \alpha\log C\) (DUST3R §3.2); MASt3R InfoNCE eşleme kaybı (MAST3R §3).
- XFeat, SEA-RAFT, FoundationStereo, RAFT-Stereo, MASt3R-SfM, MASt3R-SLAM makaleleri indirilmedi: adla anılır, ayrıntı uydurulmaz.
