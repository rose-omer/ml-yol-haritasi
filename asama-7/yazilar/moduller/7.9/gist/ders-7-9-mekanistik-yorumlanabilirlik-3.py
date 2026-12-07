# ---------------------------------------------------------------------------
# Bölüm 1: Artık akışın ayrışması
# ---------------------------------------------------------------------------
IOI_ISTEM = "When Mary and John went to the store, John gave a drink to"


def bolum_ayrisma(model):
    baslik("1. Artık akışın blok çıkışlarının toplamı olarak ayrışması")
    L = model.cfg.n_layers
    toks = model.to_tokens(IOI_ISTEM)
    logit, cache = model.run_with_cache(toks)
    print(f"istem: {IOI_ISTEM!r}; token sayısı (BOS dahil): {toks.shape[1]}")
    print("token'lar:", [model.to_string(t) for t in toks[0]])
    emb, pos = son_konum(cache["hook_embed"]), son_konum(cache["hook_pos_embed"])
    attn = [son_konum(cache[f"blocks.{l}.hook_attn_out"]) for l in range(L)]
    mlp = [son_konum(cache[f"blocks.{l}.hook_mlp_out"]) for l in range(L)]
    toplam = emb + pos + sum(attn) + sum(mlp)
    son = son_konum(cache[f"blocks.{L - 1}.hook_resid_post"])
    fark = (toplam - son).abs().max().item()
    boy = son.abs().max().item()
    print(f"terim sayısı: 1 (gömme) + 1 (konum) + {L} (dikkat) + {L} (MLP) = {2 + 2 * L}")
    kontrol("embed + pos + Σ attn_out + Σ mlp_out = resid_post[11]", fark < 1e-3 * boy,
            f"en büyük mutlak fark {fark:.2e}, en büyük eleman {boy:.1f}")
    # ara nokta: resid_mid = resid_pre + attn_out
    ara = son_konum(cache["blocks.5.hook_resid_pre"]) + attn[5]
    fark2 = (ara - son_konum(cache["blocks.5.hook_resid_mid"])).abs().max().item()
    kontrol("resid_mid[5] = resid_pre[5] + attn_out[5]", fark2 < 1e-3, f"fark {fark2:.2e}")
    # son LN + açma: ayrışmadan logit
    lg = logit_hesapla(model, toplam)[0]
    fark3 = (lg - logit[0, -1]).abs().max().item()
    kontrol("açma(LN(toplam)) = modelin logit'i", fark3 < 1e-2, f"en büyük logit farkı {fark3:.2e}")
    ort = max(c.mean().abs().item() for c in [emb, pos] + attn + mlp)
    print(f"bileşen vektörlerinin en büyük |ortalaması| (merkezlenmiş yazma ağırlıkları): {ort:.2e}")
    print("normlar ||bileşen|| son konumda: gömme {:.1f}, konum {:.1f}, dikkat 0: {:.1f}, MLP 0: {:.1f}, "
          "dikkat 9: {:.1f}, MLP 11: {:.1f}; resid_post[11]: {:.1f}".format(
              emb.norm(), pos.norm(), attn[0].norm(), mlp[0].norm(), attn[9].norm(), mlp[11].norm(), son.norm()))
