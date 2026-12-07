# ---------------------------------------------------------------------------
# Çizim
# ---------------------------------------------------------------------------
def ciz(lens, ind, harita, dla, sweep, oyun, saf):
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    stil = ["tab:blue", "tab:orange"]
    for (istem, hedef, p, s), c in zip(lens, stil):
        ax[0].plot(range(len(p)), p, "o-", color=c, label=f"{istem[:22]}… → {hedef.strip()}")
        ax[1].plot(range(len(s)), s, "o-", color=c)
    ax[0].set_xlabel("artık akış durumu (0 = gömme+konum, k = blok k-1 çıkışı)")
    ax[0].set_ylabel("p(hedef)")
    ax[0].legend(fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("artık akış durumu")
    ax[1].set_ylabel("hedefin sırası (1 = en olası)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_logit_mercegi.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, m, bas, cm in [(ax[0], ind, "indüksiyon puanı", "viridis"), (ax[1], harita, "yamama etkisi (0-1)", "viridis"),
                          (ax[2], dla, "IOI: DLA (logit farkı)", "RdBu_r")]:
        vm = np.abs(m).max() if cm == "RdBu_r" else None
        im = a.imshow(m, cmap=cm, vmin=-vm if vm else None, vmax=vm, origin="lower", aspect="auto")
        a.set_xlabel("başlık")
        a.set_ylabel("katman")
        a.set_title(bas)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_devre_haritasi.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].plot([o[0] for o in oyun], [o[1] for o in oyun], "o-")
    ax[0].set_xlabel("seyreklik S")
    ax[0].set_ylabel("temsil edilen öznitelik (2 boyutta, 5 öznitelikten)")
    ax[0].set_title("oyuncak süperpozisyon")
    ax[1].plot([s[2]["l0"] for s in sweep], [s[2]["kurt"] for s in sweep], "o-")
    for s in sweep:
        ax[1].annotate(f"α={s[0]:g}", (s[2]["l0"], s[2]["kurt"]), fontsize=7)
    ax[1].set_xlabel("L0 (etkin öznitelik sayısı)")
    ax[1].set_ylabel("kurtarılan CE oranı")
    ax[1].set_title("SAE: seyreklik ve sadakat")
    sf, sn, sr = saf
    ax[2].hist([sf, sn, sr], bins=np.linspace(0, 1, 11), label=["SAE özniteliği", "nöron", "rastgele taban"])
    ax[2].set_xlabel("token saflığı")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_sae.png", dpi=130)
    plt.close(fig)


def main():
    import transformers
    import transformer_lens
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__} | "
          f"transformer_lens {getattr(transformer_lens, '__version__', '?')} | aygıt {torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'}")
    model = gpt2_yukle()
    c = model.cfg
    print(f"GPT-2 small: {c.n_layers} katman, {c.n_heads} başlık, d = {c.d_model}, d_baş = {c.d_head}, "
          f"normalleştirme {c.normalization_type}")
    with torch.no_grad():
        bolum_ayrisma(model)
        lens = bolum_logit_mercegi(model)
        dla = bolum_dla(model)
        ind, onc, duz, onc_duz = bolum_induksiyon(model)
        bolum_devre(model, ind, onc, duz, onc_duz)
        harita = bolum_yamama(model, duz)
        bolum_ablation(model, ind, duz, onc_duz)
    del model
    torch.cuda.empty_cache()
    oyun = bolum_superpozisyon()
    sweep, secim, saf = bolum_sae()
    ciz(lens, ind, harita, dla, sweep, oyun, saf)
    zirve = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0
    baslik("Özet")
    print(f"tepe GPU belleği {zirve:.2f} GB; toplam süre {time.time() - T0:.0f} s")
    kontrol("tepe GPU belleği < 6 GB", zirve < 6.0, f"{zirve:.2f} GB")


if __name__ == "__main__":
    main()
