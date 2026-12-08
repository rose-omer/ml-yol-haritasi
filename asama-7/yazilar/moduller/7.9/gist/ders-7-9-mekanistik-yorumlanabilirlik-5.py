# ---------------------------------------------------------------------------
# Bölüm 3: Doğrudan logit katkısı, IOI
# ---------------------------------------------------------------------------
ISIMLER = [" Mary", " John", " Tom", " Anna", " James", " Sarah", " David", " Emma", " Mark", " Laura"]
SABLONLAR = ["When {a} and {b} went to the store, {b} gave a drink to",
             "Then, {a} and {b} had a lot of fun at the school. {b} gave a bone to"]


def ioi_veri(model, n=48, tohum=SEED):
    g = np.random.default_rng(tohum)
    for i in ISIMLER:
        assert model.to_tokens(i, prepend_bos=False).shape[1] == 1, i
    metinler, io_id, s_id, tur = [], [], [], []
    for k in range(n):
        io, s = g.choice(len(ISIMLER), 2, replace=False)
        io_ad, s_ad = ISIMLER[io].strip(), ISIMLER[s].strip()
        sab = SABLONLAR[k % 2]
        abba = (k // 2) % 2 == 0       # ABBA: "A ve B ... B verdi"; BABA: "B ve A ... B verdi"
        sab2 = sab if abba else sab.replace("{a} and {b}", "{b} and {a}")
        metinler.append(sab2.format(a=io_ad, b=s_ad))
        tur.append("ABBA" if abba else "BABA")
        io_id.append(model.to_tokens(ISIMLER[io], prepend_bos=False)[0, 0].item())
        s_id.append(model.to_tokens(ISIMLER[s], prepend_bos=False)[0, 0].item())
    toks = model.to_tokens(metinler)
    return metinler, toks, torch.tensor(io_id, device=toks.device), torch.tensor(s_id, device=toks.device), tur


def bolum_dla(model):
    baslik("3. Doğrudan logit katkısı (DLA) ve dolaylı nesne tanıma (IOI)")
    L, H = model.cfg.n_layers, model.cfg.n_heads
    metinler, toks, io, s, tur = ioi_veri(model)
    B = toks.shape[0]
    print(f"{B} istem, {toks.shape[1]} token (BOS dahil), iki şablon, ABBA ve BABA düzeni; ilk iki istem:")
    for m in metinler[:2]:
        print("  ", m)
    logit, cache = model.run_with_cache(toks)
    ld = logit[:, -1].gather(1, io[:, None])[:, 0] - logit[:, -1].gather(1, s[:, None])[:, 0]
    dogru = (logit[:, -1].argmax(-1) == io).float().mean().item()
    print(f"ortalama logit farkı (IO - S) = {ld.mean().item():.3f}; en olası token = IO oranı {dogru:.3f}")
    w = (model.W_U.T[io] - model.W_U.T[s])                       # (B, d)
    son = son_konum(cache[f"blocks.{L - 1}.hook_resid_post"])
    ol = (son - son.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()   # LN ölçeği (B, 1)

    def katki(v):                                                 # v: (B, d) bileşen -> (B,)
        return ((v - v.mean(-1, keepdim=True)) / ol * w).sum(-1)

    emb, pos = katki(son_konum(cache["hook_embed"])), katki(son_konum(cache["hook_pos_embed"]))
    bo = katki(model.b_O.sum(0)[None].expand(B, -1))
    kafa = torch.zeros(L, H, device=toks.device)
    mlp = torch.zeros(L, device=toks.device)
    for l in range(L):
        z = cache[f"blocks.{l}.attn.hook_z"][:, -1]               # (B, H, dh)
        sonuc = torch.einsum("bhd,hdm->bhm", z, model.W_O[l])     # (B, H, d)
        for h in range(H):
            kafa[l, h] = katki(sonuc[:, h]).mean()
        mlp[l] = katki(son_konum(cache[f"blocks.{l}.hook_mlp_out"])).mean()
    sapma = (model.b_U[io] - model.b_U[s]).mean()
    toplam = emb.mean() + pos.mean() + bo.mean() + kafa.sum() + mlp.sum() + sapma
    kontrol("Σ katkılar + b_U farkı = logit farkı", abs(toplam.item() - ld.mean().item()) < 1e-2,
            f"toplam {toplam.item():.4f}, logit farkı {ld.mean().item():.4f}")
    print(f"gömme {emb.mean().item():+.3f}, konum {pos.mean().item():+.3f}, b_O {bo.mean().item():+.3f}, "
          f"b_U farkı {sapma.item():+.3f}, Σ dikkat başlıkları {kafa.sum().item():+.3f}, Σ MLP {mlp.sum().item():+.3f}")
    duz = [(kafa[l, h].item(), l, h) for l in range(L) for h in range(H)]
    duz.sort(reverse=True)
    print("en büyük pozitif başlıklar (L.H: katkı):", ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in duz[:6]))
    print("en büyük negatif başlıklar:", ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in duz[::-1][:4]))
    print("MLP katkıları (katman: katkı):", ", ".join(f"{l}: {mlp[l].item():+.2f}" for l in range(L)))
    return kafa.cpu().numpy()
