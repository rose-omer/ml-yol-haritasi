def diffusers_bolumu():
    import cv2
    from PIL import Image
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
    baslik("6. Diffusers: Stable Diffusion 1.5 + lllyasviel/sd-controlnet-canny (512x512, fp16)")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cn = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn, torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False).to(CIHAZ)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    print(f"yükleme süresi {time.time() - t0:.1f} s")
    nu, nc = parametre(pipe.unet.parameters()), parametre(cn.parameters())
    print(f"UNet parametresi {nu / 1e6:.1f} M; ControlNet parametresi {nc / 1e6:.1f} M (oran {nc / nu:.3f})")

    sifirlar = [(k, v) for k, v in cn.state_dict().items() if k.startswith(("controlnet_down_blocks", "controlnet_mid_block")) and k.endswith("weight")]
    print(f"eğitilmiş ControlNet'te {len(sifirlar)} sıfır evrişim (12 atlama + 1 orta): çekirdek {tuple(sifirlar[0][1].shape[2:])}; "
          f"|W| en küçük satır normu {min(v.float().abs().max().item() for _, v in sifirlar):.4f}, hepsi sıfırdan farklı: {all(v.abs().max() > 0 for _, v in sifirlar)}")
    print(f"  kondisyon kodlayıcının son evrişimi (Z1 görevi) en büyük |W| = {cn.controlnet_cond_embedding.conv_out.weight.abs().max().item():.4f}")

    # --- başlangıç eşitliği: from_unet (ControlNet'in tazelendiği hâl)
    torch.manual_seed(0)
    cn0 = ControlNetModel.from_unet(pipe.unet).to(CIHAZ, torch.float16)
    print(f"from_unet: kondisyon kodlayıcının son evrişimi en büyük |W| = {cn0.controlnet_cond_embedding.conv_out.weight.abs().max().item():.1f}; "
          f"13 sıfır evrişimin en büyük |W| = {max(v.abs().max().item() for k, v in cn0.state_dict().items() if k.startswith(('controlnet_down_blocks', 'controlnet_mid_block')) and k.endswith('weight')):.1f}")
    z = torch.randn(1, 4, 64, 64, device=CIHAZ, dtype=torch.float16)
    emb = pipe.encode_prompt("a building", CIHAZ, 1, False)[0]
    cond = torch.rand(1, 3, 512, 512, device=CIHAZ, dtype=torch.float16)
    tt = torch.tensor([500], device=CIHAZ)
    with torch.no_grad():
        dr, mr = cn0(z, tt, encoder_hidden_states=emb, controlnet_cond=cond, return_dict=False)
        e0 = pipe.unet(z, tt, encoder_hidden_states=emb).sample
        e1 = pipe.unet(z, tt, encoder_hidden_states=emb, down_block_additional_residuals=dr, mid_block_additional_residual=mr).sample
    print(f"from_unet ControlNet: 12 atlama + orta artığın en büyük |değeri| = {max([r.abs().max().item() for r in dr] + [mr.abs().max().item()]):.1f}; "
          f"UNet çıktısı artıklı ve artıksız en büyük fark = {(e1 - e0).abs().max().item():.1f}")
    del cn0, dr, mr, e0, e1
    torch.cuda.empty_cache()

    # --- çıkarım
    im = cv2.imread(str(OPENCV / "building.jpg"))
    h, w = im.shape[:2]
    s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    canny = cv2.Canny(im, 100, 200)
    kanny_pil = Image.fromarray(np.stack([canny] * 3, 2))
    print(f"kaynak: asama-4/veri/opencv/building.jpg, orta kare kırpma, 512x512; Canny(100, 200): kenar oranı {(canny > 0).mean():.4f}")
    istem, neg = "a building, high quality, detailed", "low quality, blurry"
    sonuc = {}
    for ad, ist, olcek, gs in [("s = 0.0", istem, 0.0, 7.5), ("s = 0.5", istem, 0.5, 7.5), ("s = 1.0", istem, 1.0, 7.5),
                               ("s = 1.5", istem, 1.5, 7.5), ("istemsiz, s = 1.0", "", 1.0, 7.5), ("istemsiz, s = 1.0, w/o CFG", "", 1.0, 1.0)]:
        gen = torch.Generator(device=CIHAZ).manual_seed(0)
        tt0 = time.time()
        out = pipe(ist, image=kanny_pil, num_inference_steps=20, guidance_scale=gs, controlnet_conditioning_scale=olcek,
                   negative_prompt=neg if ist else None, generator=gen).images[0]
        torch.cuda.synchronize()
        sure = time.time() - tt0
        arr = np.array(out)
        f1 = canny_f1(cv2.Canny(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), 100, 200), canny)
        sonuc[ad] = (arr, f1)
        print(f"  {ad:28s} guidance {gs}: Canny F1 (2 piksel hoşgörü) = {f1:.4f}  süre {sure:.1f} s")
    print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
