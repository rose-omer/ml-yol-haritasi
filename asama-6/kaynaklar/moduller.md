# Aşama 6 — modül notları (Modül 1-7)

Ortak kaynak tablosu, ortam ve GPU kuralı: `ortak.md`. Aşağıdaki formüller derste kaynak metinle karşılaştırılarak yazılır; denklem numaralarını metinden doğrula.

## Modül 1 (0001-0005): değerlendirme, VAE, GAN, flow
- FID \(= \|\mu_1 - \mu_2\|^2 + \mathrm{Tr}(\Sigma_1 + \Sigma_2 - 2(\Sigma_1\Sigma_2)^{1/2})\) (1706.08500). `scipy.linalg.sqrtm` sanal kısım üretebilir; gerçek kısım alınır, sanal kısmın büyüklüğü raporlanır. FID küçük örnekte yukarı yanlıdır.
- MNIST FID'i: Inception yerine küçük MNIST sınıflandırıcısının öznitelikleri (müfredat kuralı); değerler Inception FID'iyle karşılaştırılamaz — derste yazılır.
- ELBO \(\ln p(x) \ge \mathbb E_q[\ln p(x|z)] - \mathrm{KL}(q(z|x)\|p(z))\) (1312.6114 (3)); Gauss KL kapalı biçimi (Ek B). Yeniden parametreleme \(z = \mu + \sigma\odot\epsilon\).
- GAN: \(D^* = p_d/(p_d + p_g)\), \(C(G) = -\ln 4 + 2\,\mathrm{JSD}(p_d\|p_g)\) (1406.2661 Önerme 1, Teorem 1). Doymayan kayıp \(-\ln D(G(z))\).
- Flow: \(\ln p_X(x) = \ln p_Z(f(x)) + \ln|\det \partial f/\partial x|\); RealNVP afin bağlaşım, log-det \(= \sum s\) (1605.08803 §3.3).

## Modül 2 (0006-0009): DDPM
- \(q(x_t|x_0) = \mathcal N(\sqrt{\bar\alpha_t}x_0, (1-\bar\alpha_t)I)\) (2006.11239 (4)).
- Sonsal \(\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t\), \(\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t\) ((6)-(7)).
- \(L_{simple}\) (14); doğrusal \(\beta\): \(10^{-4}\) → 0,02, \(T = 1000\) (§4). Kosinüs takvim 2102.09672 (17), \(s = 0{,}008\).
- \(v\)-parametreleme: Progressive Distillation 2202.00512 (Ek D) kaynaktır.
- 0009 eğitimi: ≤ 15 dk, küçük U-Net; adım sayısı ve süre derste.

## Modül 3 (0010-0015): skor, SDE, DDIM, EDM, yönlendirme
- DSM hedefi \(-\epsilon/\sigma\); tavlanmış Langevin (1907.05600 Algoritma 1).
- Olasılık akışı ODE'si (2011.13456 (13)): \(dx = [f - \frac12 g^2\nabla\ln p_t]dt\).
- DDIM güncellemesi (2010.02502 (12)); \(\eta = 0\) deterministik.
- EDM: Algoritma 1 (Heun), \(\sigma\) zaman ölçeği; DPM-Solver-1 = DDIM (2206.00927 §4).
- **Dikkat (CFG ölçeği):** 2207.12598: \(\tilde\epsilon = (1+w)\epsilon(x,c) - w\epsilon(x)\). Diffusers `guidance_scale` \(s = 1 + w\). Müfredattaki \(w \in \{0,1,3,7\}\) hangi biçimde olduğu derste açıkça yazılır.

## Modül 4 (0016-0018): flow matching
- **Dikkat (zaman yönü):** Lipman (2210.02747) \(t = 0\) gürültü, \(t = 1\) veri; Rectified Flow (2209.03003) \(X_t = tX_1 + (1-t)X_0\), \(X_0\) gürültü; SD3 (2403.03206) \(z_t = (1-t)x_0 + t\epsilon\), \(t = 0\) veri. Derste tek kural seçilir ve her kaynakla eşleme yazılır.
- CFM kaybı \(\|v_\theta(x_t,t) - (x_1 - x_0)\|^2\) (koşullu OT yolu, \(\sigma_{min} \to 0\)).
- Reflow: eğitilmiş akışla \((X_0, \hat X_1)\) çiftleri, yeniden eğitim; düzlük ölçüsü 2209.03003'teki tanım.
- 0018: Ders 0003 VAE'sinin gizil uzayı.

## Modül 5 (0019-0021): latent difüzyon, DiT, MMDiT
- SD VAE ölçek çarpanı 0,18215 (`vae.config.scaling_factor`); 8× uzamsal sıkıştırma, 4 kanal.
- DiT adaLN-Zero: kapı ve ölçek sıfır başlatılır → blok başlangıçta kimlik (2212.09748 §3.2).
- SD3 zaman kaydırma ve logit-normal örnekleme (2403.03206 §3.1 ve §5.3.2): formülü metinden al.
- FLUX.1: teknik rapor yok; mimari ifadeleri resmî model kartı ve diffusers kaynak kodundan; doğrulanamayan ayrıntı yazılmaz.

## Modül 6 (0022-0026): damıtma, tutarlılık, ControlNet, LoRA, video
- Tutarlılık: \(f_\theta(x,t) = c_{skip}(t)x + c_{out}(t)F_\theta(x,t)\), \(c_{skip}(\epsilon) = 1\) (2303.01469 (7)).
- ControlNet sıfır evrişim: başlangıçta çıktı değişmez, gradyan akar (2302.05543 §3.1).
- LoRA: \(W_0 + \frac{\alpha}{r}BA\), \(B = 0\) başlangıç (2106.09685 §4.1).
- Diffusers ControlNet: `StableDiffusionControlNetPipeline` + `lllyasviel/sd-controlnet-canny` + `stable-diffusion-v1-5/stable-diffusion-v1-5`; 512², fp16, GPU kilidiyle; kenar görüntüsü `asama-4/veri/opencv/` örneklerinden.
- MeanFlow (2025) indirilmedi; formül derste türetilir, adla anılır.

## Modül 7 (0027-0030): NeRF, 3DGS, ileri beslemeli 3B
- NeRF görüntüleme \(\hat C = \sum_i T_i(1 - e^{-\sigma_i\delta_i})c_i\), \(T_i = \exp(-\sum_{j<i}\sigma_j\delta_j)\) (2003.08934 (3)); konum kodlaması \(L = 10\) (konum), 4 (yön) (§5.1).
- 3DGS: \(\Sigma = RSS^\top R^\top\) (2308.04079 (6)); \(\Sigma' = JW\Sigma W^\top J^\top\) (5); alfa birleştirme önden arkaya; SH derecesi 3.
- 0030: LRM, pixelSplat, MVSplat yalnız kavramsal; çalıştırma yok (ağırlık ve GPU gereksinimi); kod müfredattaki geri izdüşüm testidir.
