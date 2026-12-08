# ---------------------------------------------------------------------------
# Bölüm 2: Logit merceği
# ---------------------------------------------------------------------------
LENS_ISTEMLER = [(IOI_ISTEM, " Mary"), ("Paris is the capital of France. Berlin is the capital of", " Germany")]


def bolum_logit_mercegi(model):
    baslik("2. Logit merceği (logit lens)")
    L = model.cfg.n_layers
    sonuclar = []
    for istem, hedef in LENS_ISTEMLER:
        toks = model.to_tokens(istem)
        logit, cache = model.run_with_cache(toks)
        h_id = model.to_tokens(hedef, prepend_bos=False)[0, 0].item()
        durumlar = [("gömme+konum", son_konum(cache["blocks.0.hook_resid_pre"]))]
        durumlar += [(f"blok {l}", son_konum(cache[f"blocks.{l}.hook_resid_post"])) for l in range(L)]
        print(f"\nistem: {istem!r}; hedef {hedef!r} (id {h_id})")
        print(f"{'durum':<12}{'en olası':<12}{'p(en olası)':>12}{'p(hedef)':>12}{'hedef sırası':>14}")
        p_hedef, sira = [], []
        for ad, x in durumlar:
            p = logit_hesapla(model, x)[0].softmax(-1)
            en = p.argmax().item()
            s = (p > p[h_id]).sum().item() + 1
            p_hedef.append(p[h_id].item())
            sira.append(s)
            print(f"{ad:<12}{model.to_string(en)!r:<12}{p[en].item():>12.4f}{p[h_id].item():>12.4f}{s:>14d}")
        fark = (logit_hesapla(model, durumlar[-1][1])[0] - logit[0, -1]).abs().max().item()
        kontrol("son durum (blok 11) merceği = modelin logit'i", fark < 1e-2, f"fark {fark:.2e}")
        sonuclar.append((istem, hedef, p_hedef, sira))
    return sonuclar
