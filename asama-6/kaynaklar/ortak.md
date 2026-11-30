# Aşama 6 — ortak kaynaklar ve kurallar

Araştırma: 2026-12-01. Metinler `asama-6/kaynaklar/metin/` altında (git'e girmez; dosya adı arXiv numarasıdır, "=== SAYFA n ===" PDF sayfasıdır). `udl.txt` UDL kitabıdır.

## Kitap ve öğretici
| Kısa ad | Kaynak | Metin |
|---|---|---|
| UDL | Prince. Understanding Deep Learning (2023; PDF 2026-09-02): Böl. 14 denetimsiz, 15 GAN, 16 normalizing flow, 17 VAE, 18 difüzyon | udl.txt |
| LUO | Luo. Understanding Diffusion Models: A Unified Perspective (2022) | 2208.11970.txt |
| FMG | Lipman ve ark. Flow Matching Guide and Code (2024) | 2412.06264.txt |

## Makaleler
| Ders | Makale | arXiv |
|---|---|---|
| 0001 | FID (Heusel, TTUR); Inception Score (Salimans); Improved Precision and Recall (Kynkäänniemi) | 1706.08500; 1606.03498; 1904.06991 |
| 0002-0003 | Auto-Encoding Variational Bayes | 1312.6114 |
| 0004 | Generative Adversarial Nets | 1406.2661 |
| 0005 | Variational Inference with Normalizing Flows; RealNVP; Glow | 1505.05770; 1605.08803; 1807.03039 |
| 0006-0009 | DDPM; Improved DDPM (kosinüs takvim) | 2006.11239; 2102.09672 |
| 0010 | NCSN (skor eşleme, tavlanmış Langevin); EBM eğitimi | 1907.05600; 2101.03288 |
| 0011 | Score-Based Generative Modeling through SDEs | 2011.13456 |
| 0012 | DDIM | 2010.02502 |
| 0013 | EDM; DPM-Solver | 2206.00364; 2206.00927 |
| 0014 | Classifier guidance (Diffusion Models Beat GANs); Classifier-Free Guidance | 2105.05233; 2207.12598 |
| 0016 | Flow Matching | 2210.02747 |
| 0017 | Rectified Flow | 2209.03003 |
| 0019 | Latent Diffusion | 2112.10752 |
| 0020 | DiT | 2212.09748 |
| 0021 | SD3 (Scaling Rectified Flow Transformers) | 2403.03206 |
| 0022 | Progressive Distillation; DMD; ADD | 2202.00512; 2311.18828; 2311.17042 |
| 0023 | Consistency Models; LCM | 2303.01469; 2310.04378 |
| 0024 | ControlNet | 2302.05543 |
| 0025 | LoRA | 2106.09685 |
| 0026 | Video Diffusion Models; Stable Video Diffusion | 2204.03458; 2311.15127 |
| 0027 | NeRF | 2003.08934 |
| 0028-0029 | 3D Gaussian Splatting | 2308.04079 |
| 0030 | LRM; pixelSplat; MVSplat | 2311.04400; 2312.12337; 2403.14627 |

İndirilmeyenler (yalnız adla anılır, sayfa/denklem numarası verilmez): IWAE (Burda 2016), WGAN, R1 (Mescheder 2018), FLUX.1 (teknik rapor yok), MeanFlow (2025), Sora/Veo teknik raporları, DUSt3R/VGGT (Aşama 4'te).

## Ortam
- `C:/iyex/githup/ml-yol-haritasi/asama-5/.venv-gpu/Scripts/python.exe` (Aşama 5 ile ortak): torch 2.15.0+cu132, torchvision 0.29, diffusers 0.43.0, transformers 5.24.1, einops 0.8.2, timm, SciPy, Matplotlib.
- GPU kuralı Aşama 5 ile aynı: GPU kullanan her betik `C:/iyex/githup/ml-yol-haritasi/araclar/gpu_calistir.py` ile çalıştırılır (tek GPU süreci, bellek kapısı). GPU'nun ~7 GB'ı canlı uygulamada; tepe bellek 6 GB altında. Tek çalıştırma ≤ 15 dakika (proje dersleri dahil; gerekirse model ve epoch küçültülür, derste yazılır).
- Veri `asama-6/veri/` (MNIST torchvision ile), ağırlıklar Hugging Face önbelleği. Yalnız resmî depolar: `stabilityai/sd-vae-ft-mse`, `stable-diffusion-v1-5/stable-diffusion-v1-5`, `lllyasviel/sd-controlnet-canny`. Erişim onayı isteyen model (SD3, FLUX.1-dev) indirilmez; ilgili adım "bu makinede çalıştırılmadı" diye işaretlenir.
- Ders 0003'teki VAE Ders 0018'de, Ders 0009 modeli 0012 ve 0014'te, Ders 0020 DiT'i 0024-0025'te yeniden kullanılır: dosyalar `asama-6/kod/` altında; yoksa (paralel yazım) kendi dosyanda aynı arayüzü kur, "Ders 00NN'deki modelin aynısı" de.
