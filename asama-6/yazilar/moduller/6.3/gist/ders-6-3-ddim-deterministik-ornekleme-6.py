# ============================================================ 3. model, örnekleyici, DDPM ile cebir
baslik("3. Ders 0009 modeli ve DDIM örnekleyicisi")
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"torch {torch.__version__}, cihaz {cihaz}, {torch.cuda.get_device_name(0) if cihaz == 'cuda' else ''}")
model, kayit = d9.ddpm_yukle(cihaz)
P = sum(p.numel() for p in model.parameters())
print(f"model: Ders 0009 U-Net, {P / 1e6:.2f} M parametre, kayıttan seçilen {kayit['secilen']}; eğitim yok, ağ aynı")
sk = torch.load(d9.SINIFLANDIRICI, map_location=cihaz, weights_only=False)
sinif = d9.Siniflandirici().to(cihaz)
sinif.load_state_dict(sk["durum"])
sinif.eval()
mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]

import torchvision
tv_test = torchvision.datasets.MNIST(root=str(d9.VERI), train=False, download=True)
Xtest = (tv_test.data.float() / 255.0 * 2 - 1).unsqueeze(1).to(cihaz)

# DDPM Algoritma 2 (Ders 0009, denklem (11)) ortalaması = eta = 1 DDIM ortalaması (ağ çıktısında, float64)
with torch.no_grad():
    xb64 = Xtest[:64]
    en = 0.0
    for t in (1000, 800, 500, 200, 50, 10, 2):
        e0 = torch.randn(64, 1, 28, 28, device=cihaz, generator=torch.Generator(device=cihaz).manual_seed(t))
        xt_ = math.sqrt(AB[t]) * xb64 + math.sqrt(1 - AB[t]) * e0
        eh_ = eps_tahmin(model, xt_, t).double()
        xt64 = xt_.double()
        be = 1 - AB[t] / AB[t - 1]
        ddpm_ort = (1 / math.sqrt(AB[t] / AB[t - 1])) * (xt64 - be / math.sqrt(1 - AB[t]) * eh_)
        x0h_ = (xt64 - math.sqrt(1 - AB[t]) * eh_) / math.sqrt(AB[t])
        a0, ce, _ = adim_katsayilari(t, t - 1, 1.0)
        ddim_ort = a0 * x0h_ + ce * eh_
        en = max(en, float((ddpm_ort - ddim_ort).abs().max()))
    print(f"ağ çıktısıyla: DDPM Alg. 2 ortalaması ile eta = 1 DDIM ortalaması, 7 zaman adımında en büyük |fark| = {en:.2e}")
