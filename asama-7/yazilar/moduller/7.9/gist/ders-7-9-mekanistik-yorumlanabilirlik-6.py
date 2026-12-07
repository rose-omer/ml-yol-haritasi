# ---------------------------------------------------------------------------
# Bölüm 4: İndüksiyon başlıkları
# ---------------------------------------------------------------------------
def tekrar_dizisi(model, B=32, L=50, tohum=SEED):
    """[BOS] X X: X, [1000, 50000) aralığında düzgün rastgele L token. Ayrıca bozuk ikinci yarı için Y."""
    g = uretec(tohum)
    bos = model.tokenizer.bos_token_id
    X = torch.randint(1000, 50000, (B, L), generator=g)
    Y = torch.randint(1000, 50000, (B, L), generator=g)
    b = torch.full((B, 1), bos)
    return torch.cat([b, X, X], 1).to(DEV), torch.cat([b, X, Y], 1).to(DEV), X.to(DEV), Y.to(DEV)


def kayip_konumlar(logit, toks):
    """Her konumda bir sonraki token'ın kaybı: (B, T-1); konum q, toks[q+1]'i tahmin eder."""
    lp = logit[:, :-1].float().log_softmax(-1)
    return -lp.gather(2, toks[:, 1:, None])[..., 0]


def bolum_induksiyon(model, L=50):
    baslik("4. İndüksiyon başlıkları: tekrar eden rastgele dizi")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, _, X, _ = tekrar_dizisi(model, L=L)
    B, T = temiz.shape
    isim = lambda n: n.endswith("hook_pattern")                   # noqa: E731
    isim2 = lambda n: n.endswith("hook_pattern") or n.endswith("attn.hook_z") or n.endswith("blocks.11.hook_resid_post")  # noqa: E731
    logit, cache = model.run_with_cache(temiz, names_filter=isim2)
    kay = kayip_konumlar(logit, temiz)
    ilk = kay[:, 1:L].mean().item()                               # q=1..L-1: X_2..X_L (BOS -> X_1 hariç)
    ikinci = kay[:, L + 1:2 * L].mean().item()                    # q=L+1..2L-1: ikinci kopya, X_2..X_L
    print(f"dizi: [BOS] X X, |X| = {L}, toplam {T} token, B = {B}")
    print(f"ortalama kayıp, ilk yarı: {ilk:.3f} nat; ikinci yarı: {ikinci:.3f} nat; fark {ikinci - ilk:+.3f}; "
          f"düzgün kayıp ln(50257) = {np.log(50257):.3f}")
    kontrol("ikinci yarı kaybı ilk yarıdan en az 5 nat düşük", ikinci < ilk - 5)
    ind = torch.zeros(nL, H)
    onc = torch.zeros(nL, H)
    for l in range(nL):
        p = cache[f"blocks.{l}.attn.hook_pattern"]                # (B, H, T, T)
        d = torch.diagonal(p, offset=-(L - 1), dim1=-2, dim2=-1)  # (B, H, T-L+1): sorgu q, anahtar q-(L-1)
        ind[l] = d[..., 2:L + 1].mean((0, -1)).cpu()              # q = L+1 .. 2L-1
        onc[l] = torch.diagonal(p, offset=-1, dim1=-2, dim2=-1).mean((0, -1)).cpu()
    duz = sorted(((ind[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("indüksiyon puanı (ikinci yarıda q -> q-(L-1) dikkati), en yüksek 8 başlık:")
    for v, l, h in duz[:8]:
        print(f"  başlık {l}.{h}: puan {v:.3f}; önceki-token puanı {onc[l, h].item():.3f}")
    ayri = [(l, h) for _, l, h in duz if ind[l, h] > 0.4]
    print(f"puanı > 0,4 olan başlık sayısı: {len(ayri)} / {nL * H}; medyan puan {ind.median().item():.4f}")
    # kopyalama: başlığın çıktısı, dikkat ettiği (sonraki) token'ın logit'ini yükseltiyor mu? (2209.11895: "Copying")
    son = cache["blocks.11.hook_resid_post"][:, L + 1:2 * L]
    sig = (son - son.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()     # LN ölçeği (B, L-1, 1)
    hedef = temiz[:, L + 2:2 * L + 1]                                                        # sonraki token = X_{j+1}
    w = model.W_U.T[hedef] - model.W_U.T.mean(0)                                             # (B, L-1, d)
    dla = torch.zeros(nL, H)
    for l in range(nL):
        o = torch.einsum("bqhd,hdm->bqhm", cache[f"blocks.{l}.attn.hook_z"][:, L + 1:2 * L], model.W_O[l])
        o = o - o.mean(-1, keepdim=True)
        dla[l] = torch.einsum("bqhm,bqm->bqh", o / sig[:, :, None, :], w).mean((0, 1)).cpu()
    dd = sorted(((dla[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("kopyalama: başlığın doğrudan logit katkısı (doğru sonraki token logit'i - ortalama logit), ikinci yarı, en yüksek 8:")
    print("  " + ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in dd[:8]))
    print("  indüksiyon puanı yüksek 5 başlığın katkısı:", ", ".join(f"{l}.{h}: {dla[l, h].item():+.2f}" for _, l, h in duz[:5]))
    onc_duz = sorted(((onc[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("önceki-token puanı en yüksek 4 başlık:", ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in onc_duz[:4]))
    return ind.numpy(), onc.numpy(), duz, onc_duz
