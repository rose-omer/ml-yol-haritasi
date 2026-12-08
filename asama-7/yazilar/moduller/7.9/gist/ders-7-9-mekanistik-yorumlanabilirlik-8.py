# ---------------------------------------------------------------------------
# Bölüm 6: Aktivasyon yamama
# ---------------------------------------------------------------------------
def metrik(logit, hedef_dogru, hedef_yanlis, L):
    """İkinci yarıda q = L+1..2L-1 için logit(doğru) - logit(yanlış) ortalaması."""
    lg = logit[:, L + 1:2 * L].float()                            # (B, L-1, V)
    a = lg.gather(2, hedef_dogru[:, :, None])[..., 0]
    b = lg.gather(2, hedef_yanlis[:, :, None])[..., 0]
    return (a - b).mean().item()


def bolum_yamama(model, duz, L=50):
    baslik("6. Aktivasyon yamama: [A A] temiz, [A B] bozuk")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, bozuk, X, Y = tekrar_dizisi(model, L=L)
    # q konumunda token toks[q]; temiz sonraki = X_{q-L+1} = toks[q+1], bozuk sonraki = Y_{q-L+1} = bozuk[q+1]
    dogru = temiz[:, L + 2:2 * L + 1]                              # q+1, q=L+1..2L-1
    yanlis = bozuk[:, L + 2:2 * L + 1]
    z_isim = lambda n: n.endswith("attn.hook_z") or n.endswith("hook_mlp_out")   # noqa: E731
    lg_t, cache_t = model.run_with_cache(temiz, names_filter=z_isim)
    lg_b = model(bozuk)
    m_t, m_b = metrik(lg_t, dogru, yanlis, L), metrik(lg_b, dogru, yanlis, L)
    print(f"logit farkı (doğru - yanlış): temiz {m_t:.3f}, bozuk {m_b:.3f}")
    kontrol("temiz farkı bozuk farktan büyük", m_t > m_b + 5)

    def norm(m):
        return (m - m_b) / (m_t - m_b)

    harita = np.zeros((nL, H))
    for l in range(nL):
        z_t = cache_t[f"blocks.{l}.attn.hook_z"]
        for h in range(H):
            def kanca(act, hook=None, h=h, z_t=z_t):
                act = act.clone()
                act[:, :, h] = z_t[:, :, h]
                return act
            lg = model.run_with_hooks(bozuk, fwd_hooks=[(f"blocks.{l}.attn.hook_z", kanca)])
            harita[l, h] = norm(metrik(lg, dogru, yanlis, L))
    mlp_etki = np.zeros(nL)
    for l in range(nL):
        def kanca_m(act, hook=None, l=l):
            return cache_t[f"blocks.{l}.hook_mlp_out"].clone()
        lg = model.run_with_hooks(bozuk, fwd_hooks=[(f"blocks.{l}.hook_mlp_out", kanca_m)])
        mlp_etki[l] = norm(metrik(lg, dogru, yanlis, L))
    srt = sorted(((harita[l, h], l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("yamanan başlık başına normalleşmiş etki (0 = bozuk, 1 = temiz), en yüksek 8:")
    print("  " + ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in srt[:8]))
    print("en düşük 3:", ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in srt[::-1][:3]))
    print("MLP çıkışı yamama (katman: etki):", ", ".join(f"{l}: {mlp_etki[l]:.3f}" for l in range(nL)))
    _, ih, hh = duz[0]
    print(f"en yüksek indüksiyon puanlı başlık {ih}.{hh}: tek başına yamama etkisi {harita[ih, hh]:.3f}")
    ilk5 = [(l, h) for _, l, h in duz[:5]]

    kancalar = []
    for l in sorted(set(a for a, _ in ilk5)):
        hs = [h for a, h in ilk5 if a == l]
        z_t = cache_t[f"blocks.{l}.attn.hook_z"]

        def kk(act, hook=None, hs=hs, z_t=z_t):
            act = act.clone()
            for h in hs:
                act[:, :, h] = z_t[:, :, h]
            return act
        kancalar.append((f"blocks.{l}.attn.hook_z", kk))
    lg = model.run_with_hooks(bozuk, fwd_hooks=kancalar)
    print(f"en yüksek 5 indüksiyon başlığı birlikte ({', '.join(f'{a}.{b}' for a, b in ilk5)}): etki {norm(metrik(lg, dogru, yanlis, L)):.3f}")
    # nedensel çapraz kontrol: temiz çalışmada aynı başlıkları bozuk z ile değiştir (gürültü verme)
    lg_b_cache = model.run_with_cache(bozuk, names_filter=lambda n: n.endswith("attn.hook_z"))[1]
    kancalar2 = []
    for l in sorted(set(a for a, _ in ilk5)):
        hs = [h for a, h in ilk5 if a == l]
        z_b = lg_b_cache[f"blocks.{l}.attn.hook_z"]

        def kk2(act, hook=None, hs=hs, z_b=z_b):
            act = act.clone()
            for h in hs:
                act[:, :, h] = z_b[:, :, h]
            return act
        kancalar2.append((f"blocks.{l}.attn.hook_z", kk2))
    lg2 = model.run_with_hooks(temiz, fwd_hooks=kancalar2)
    print(f"ters yön (gürültü verme): temiz çalışmaya bozuk z yamandı; kalan fark {metrik(lg2, dogru, yanlis, L):.3f} "
          f"(temiz {m_t:.3f}; düşen pay {(m_t - metrik(lg2, dogru, yanlis, L)) / (m_t - m_b):.3f})")
    return harita
