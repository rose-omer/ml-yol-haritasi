def sekiller(veri, modeller, beta_sonuc, ara, oyuncak, cihaz):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def izgara(goruntuler, satir):
        g = goruntuler.squeeze(1).cpu().numpy()
        n = g.shape[0] // satir
        return np.vstack([np.hstack(list(g[r * n:(r + 1) * n])) for r in range(satir)])

    x = veri["test"][:10]
    torch.manual_seed(3)
    with torch.no_grad():
        r2 = torch.sigmoid(modeller[2].coz(modeller[2].kodla(x)[0]))
        r16 = torch.sigmoid(modeller[16].coz(modeller[16].kodla(x)[0]))
        ornek = torch.sigmoid(modeller[16].coz(torch.randn(10, 16, device=cihaz)))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(izgara(torch.cat([x, r2, r16, ornek]), 4), cmap="gray")
    ax.set_yticks([14, 42, 70, 98], ["girdi", "gizil 2", "gizil 16", "önselden\nörnek (16)"])
    ax.set_xticks([])
    ax.set_title("Yeniden kurma (kodlayıcı ortalaması μ) ve önselden örnek")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_yeniden_kurma.png", dpi=130)
    plt.close(fig)

    # gizil 2: test kümesinde mu'lar ve kod çözücü manifoldu
    from scipy.stats import norm
    with torch.no_grad():
        mu = torch.cat([modeller[2].kodla(veri["test"][i:i + 2000])[0] for i in range(0, 10000, 2000)]).cpu()
        u = norm.ppf(np.linspace(0.05, 0.95, 15))
        zz = torch.tensor([[a, b] for b in u[::-1] for a in u], dtype=torch.float32, device=cihaz)
        man = torch.sigmoid(modeller[2].coz(zz))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
    sc = ax[0].scatter(mu[:, 0], mu[:, 1], c=veri["test_y"].cpu(), cmap="tab10", s=2)
    fig.colorbar(sc, ax=ax[0], ticks=range(10))
    ax[0].set_xlabel("μ₁")
    ax[0].set_ylabel("μ₂")
    ax[0].set_title("Test kümesi: kodlayıcı ortalaması (gizil 2)")
    ax[1].imshow(izgara(man, 15), cmap="gray")
    ax[1].set_axis_off()
    ax[1].set_title("Kod çözücü: z = Φ⁻¹(u), u ∈ [0,05; 0,95]²")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_gizil_2b.png", dpi=130)
    plt.close(fig)

    # ara değerleme
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(izgara(torch.cat(ara[2] + ara[16]), 4), cmap="gray")
    ax.set_yticks([14, 42, 70, 98], ["gizil 2\n1→7", "gizil 2\n3→8", "gizil 16\n1→7", "gizil 16\n3→8"])
    ax.set_xticks([])
    ax.set_title(r"Gizil uzayda doğrusal ara değerleme $z = (1-t)\mu_a + t\mu_b$, t = 0 … 1")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_ara_degerleme.png", dpi=130)
    plt.close(fig)

    # beta: yeniden kurmalar ve boyut başına KL
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    sira = []
    with torch.no_grad():
        for ad in ("beta=0,25", "beta=1", "beta=4"):
            m = beta_sonuc[ad][0]
            sira.append(torch.sigmoid(m.coz(m.kodla(x[:8])[0])))
    ax[0].imshow(izgara(torch.cat([x[:8]] + sira), 4), cmap="gray")
    ax[0].set_yticks([14, 42, 70, 98], ["girdi", "β = 0,25", "β = 1", "β = 4"])
    ax[0].set_xticks([])
    ax[0].set_title("β arttıkça yeniden kurma bulanıklaşır")
    gen = 0.2
    for k, ad in enumerate(beta_sonuc):
        klb = np.sort(beta_sonuc[ad][1][4])[::-1]
        ax[1].bar(np.arange(16) + (k - 1.5) * gen, klb, width=gen, label=ad)
    ax[1].set_yscale("log")
    ax[1].set_ylim(3e-4, 60)                      # üstte lejant için boşluk
    ax[1].set_xlabel("gizil boyut (KL'ye göre sıralı)")
    ax[1].set_ylabel("ortalama KL (nat)")
    ax[1].set_title("Boyut başına KL")
    ax[1].legend(fontsize=8, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_beta.png", dpi=130)
    plt.close(fig)

    # oyuncak varyans
    fig, ax = plt.subplots(figsize=(6, 3.6))
    c = [r[0] for r in oyuncak]
    ax.bar(np.arange(3) - 0.2, [r[1] for r in oyuncak], 0.4, label="yeniden parametreleme")
    ax.bar(np.arange(3) + 0.2, [r[2] for r in oyuncak], 0.4, label="REINFORCE")
    ax.scatter(np.arange(3) + 0.2, [r[3] for r in oyuncak], color="k", zorder=3, label="kapalı biçim")
    ax.set_yscale("log")
    ax.set_xticks(range(3), [f"c = {int(v)}" for v in c])
    ax.set_ylabel("d/dμ kestiricisinin varyansı")
    ax.set_title("f(z) = z² + c, μ = 1, σ = 0,5, tek örnek")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_varyans.png", dpi=130)
    plt.close(fig)
    print("şekiller: 0003_yeniden_kurma.png, 0003_gizil_2b.png, 0003_ara_degerleme.png, "
          "0003_beta.png, 0003_varyans.png")


if __name__ == "__main__":
    main()
