# ---------------------------------------------------------------------------
# Bölüm 7: Ablation: sıfır ve ortalama
# ---------------------------------------------------------------------------
def bolum_ablation(model, ind, duz, onc_duz, L=50):
    baslik("7. Sıfır ve ortalama ablation")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, _, _, _ = tekrar_dizisi(model, L=L)
    z_isim = lambda n: n.endswith("attn.hook_z")                  # noqa: E731
    lg0, cache = model.run_with_cache(temiz, names_filter=z_isim)
    k0 = kayip_konumlar(lg0, temiz)[:, L + 1:2 * L].mean().item()
    ilk5 = [(l, h) for _, l, h in duz[:5]]
    g = np.random.default_rng(SEED)
    zayif = [(l, h) for l in range(nL) for h in range(H) if ind[l, h] < 0.05]
    kontrol_baslik = [zayif[i] for i in g.choice(len(zayif), 5, replace=False)]

    def ablate(kume, tip):
        by = {}
        for l, h in kume:
            by.setdefault(l, []).append(h)
        kancalar = []
        for l, hs in by.items():
            ort = cache[f"blocks.{l}.attn.hook_z"].mean(0, keepdim=True)

            def kk(act, hook=None, hs=hs, ort=ort):
                act = act.clone()
                for h in hs:
                    act[:, :, h] = 0.0 if tip == "sıfır" else ort[:, :, h]
                return act
            kancalar.append((f"blocks.{l}.attn.hook_z", kk))
        lg = model.run_with_hooks(temiz, fwd_hooks=kancalar)
        return kayip_konumlar(lg, temiz)[:, L + 1:2 * L].mean().item()

    print(f"ikinci yarı kaybı (temiz): {k0:.3f} nat")
    print(f"{'küme':<34}{'sıfır':>8}{'ortalama':>10}")
    sonuc = {}
    for ad, kume in [(f"en iyi indüksiyon başlığı {duz[0][1]}.{duz[0][2]}", [ilk5[0]]),
                     ("en iyi 5 indüksiyon başlığı", ilk5),
                     (f"önceki-token başlığı {onc_duz[0][1]}.{onc_duz[0][2]}", [(onc_duz[0][1], onc_duz[0][2])]),
                     ("5 rastgele zayıf başlık (puan<0,05)", kontrol_baslik),
                     ("L0'ın 12 başlığı", [(0, h) for h in range(H)])]:
        s, o = ablate(kume, "sıfır"), ablate(kume, "ortalama")
        sonuc[ad] = (s, o)
        print(f"{ad:<34}{s:>8.3f}{o:>10.3f}")
    print("kontrol başlıkları:", ", ".join(f"{a}.{b}" for a, b in kontrol_baslik))

    # doğal metinde bağlam içi öğrenme puanı (paper: 500. token kaybı - 50. token kaybı)
    metin = VERI.read_text(encoding="utf-8")
    ids = torch.tensor(model.tokenizer.encode(metin))
    pen = 511
    n_pencere = min(96, len(ids) // pen)
    bos = model.tokenizer.bos_token_id
    pencereler = torch.stack([torch.cat([torch.tensor([bos]), ids[i * pen:(i + 1) * pen]]) for i in range(n_pencere)]).to(DEV)
    print(f"\nTinyShakespeare GPT-2 token'ı: {len(ids)}; {n_pencere} pencere × 512 token (BOS + 511)")
    idx500, idx50 = torch.arange(495, 506, device=DEV), torch.arange(45, 56, device=DEV)

    def icl(kancalar):
        topla = {500: 0.0, 50: 0.0, "500m": 0.0, "50m": 0.0}
        for i in range(0, n_pencere, 6):
            x = pencereler[i:i + 6]
            lg = model.run_with_hooks(x, fwd_hooks=kancalar) if kancalar else model(x)
            for ad, ix in (("500", idx500), ("50", idx50)):
                lp = lg[:, ix - 1].float().log_softmax(-1)
                ce = -lp.gather(2, x[:, ix][:, :, None])[..., 0]     # (b, 11)
                topla["500m" if ad == "500" else "50m"] += ce.mean(1).sum().item()
                topla[int(ad)] += ce[:, 5].sum().item()
        return {k: v / n_pencere for k, v in topla.items()}

    # ortalama ablation için başlık başına pozisyon-başına ortalama z
    yakala = {}
    ilgili = sorted(set(ilk5 + kontrol_baslik))

    def kancaci(l, h):
        def k(act, hook=None):
            yakala.setdefault((l, h), []).append(act[:, :, h].detach().clone())
            return act
        return k
    kan = [(f"blocks.{l}.attn.hook_z", kancaci(l, h)) for l, h in ilgili]
    for i in range(0, n_pencere, 6):
        model.run_with_hooks(pencereler[i:i + 6], fwd_hooks=kan)
    ort_z = {k: torch.cat(v).mean(0) for k, v in yakala.items()}   # (512, dh)

    def kanc(kume, tip):
        out = []
        for l, h in kume:
            def k(act, hook=None, h=h, l=l):
                act = act.clone()
                act[:, :, h] = 0.0 if tip == "sıfır" else ort_z[(l, h)]
                return act
            out.append((f"blocks.{l}.attn.hook_z", k))
        return out

    t = icl(None)
    print(f"{'koşul':<36}{'L500':>8}{'L50':>8}{'puan(tek)':>11}{'puan(±5)':>10}")
    print(f"{'ablation yok':<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
    icl_s = {"yok": t[500] - t[50], "yok_m": t["500m"] - t["50m"]}
    for ad, kume in [("en iyi 5 indüksiyon, ortalama", ilk5), ("5 rastgele zayıf başlık, ortalama", kontrol_baslik)]:
        t = icl(kanc(kume, "ortalama"))
        print(f"{ad:<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
        icl_s[ad] = t["500m"] - t["50m"]
    t = icl(kanc(ilk5, "sıfır"))
    print(f"{'en iyi 5 indüksiyon, sıfır':<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
    return sonuc
