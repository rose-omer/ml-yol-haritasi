# ---------------------------------------------------------------------------
# Bölüm 5: QK ve OV devreleri, K-bileşimi
# ---------------------------------------------------------------------------
def bolum_devre(model, ind, onc, duz, onc_duz, L=50):
    baslik("5. QK ve OV devreleri; önceki-token başlığı ile K-bileşimi")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    _, ih, hh = duz[0]
    ihead = (ih, hh)
    temiz, _, _, _ = tekrar_dizisi(model, B=8, L=L)
    isim = lambda n: any(n.endswith(s) for s in ("hook_pattern", "hook_v", "hook_z", "ln1.hook_normalized"))  # noqa: E731
    _, cache = model.run_with_cache(temiz, names_filter=isim)
    l, h = ihead
    pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h]            # (B, T, T)
    v = cache[f"blocks.{l}.attn.hook_v"][:, :, h]                 # (B, T, dh)
    z = cache[f"blocks.{l}.attn.hook_z"][:, :, h]                 # (B, T, dh)
    n = cache[f"blocks.{l}.ln1.hook_normalized"]                  # (B, T, d)
    f1 = (torch.einsum("bqk,bkd->bqd", pat, v) - z).abs().max().item()
    kontrol(f"başlık {l}.{h}: z = A v", f1 < 1e-4, f"fark {f1:.2e}")
    v2 = n @ model.W_V[l, h] + model.b_V[l, h]
    f2 = (v2 - v).abs().max().item()
    kontrol(f"başlık {l}.{h}: v = n W_V + b_V", f2 < 1e-3, f"fark {f2:.2e}")
    # QK: puan = (n_q W_Q + b_Q)(n_k W_K + b_K)^T / sqrt(d_h), nedensel maske, softmax
    q = n @ model.W_Q[l, h] + model.b_Q[l, h]
    k = n @ model.W_K[l, h] + model.b_K[l, h]
    sk = q @ k.transpose(1, 2) / np.sqrt(model.cfg.d_head)
    T = sk.shape[1]
    maske = torch.triu(torch.ones(T, T, device=sk.device), 1).bool()
    pat2 = sk.masked_fill(maske, float("-inf")).softmax(-1)
    f3 = (pat2 - pat).abs().max().item()
    kontrol(f"başlık {l}.{h}: A = softmax(maske(q k^T / √d_h))", f3 < 1e-4, f"fark {f3:.2e}")
    print("QK devresi W_QK = W_Q W_K^T, OV devresi W_OV = W_V W_O; boyutlar:",
          tuple((model.W_Q[l, h] @ model.W_K[l, h].T).shape), tuple((model.W_V[l, h] @ model.W_O[l, h]).shape),
          "; rütbeler:", torch.linalg.matrix_rank(model.W_Q[l, h] @ model.W_K[l, h].T).item(),
          torch.linalg.matrix_rank(model.W_V[l, h] @ model.W_O[l, h]).item())

    # K-bileşimi: W_QK(h2) W_OV(h1)^T, h2 = en iyi dört indüksiyon başlığı, h1 = önceki katmanların her başlığı
    for _, l2, h2 in duz[:4]:
        WQK = model.W_Q[l2, h2] @ model.W_K[l2, h2].T                 # (d, d)
        skor, adlar = [], []
        for a in range(l2):
            for b in range(H):
                OV = model.W_V[a, b] @ model.W_O[a, b]                # (d, d)
                skor.append((WQK @ OV.T).norm() / (WQK.norm() * OV.norm()))
                adlar.append((a, b))
        skor = torch.stack(skor).cpu().numpy()
        sira = np.argsort(-skor)
        i411 = adlar.index((4, 11))
        print(f"K-bileşim skoru, h2 = {l2}.{h2} ({len(adlar)} önceki başlık): medyan {np.median(skor):.4f}; "
              f"en yüksek 3: " + ", ".join(f"{adlar[i][0]}.{adlar[i][1]}: {skor[i]:.4f}" for i in sira[:3])
              + f"; 4.11: {skor[i411]:.4f}, sıra {int((skor > skor[i411]).sum()) + 1}")
