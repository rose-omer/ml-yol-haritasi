def veri_yukle():
    """(val_x uint8, val_y ImageNet indeksi, cal_x uint8) — ilk çağrıda önbelleğe yazar."""
    f = {k: GECICI / f"0015_{k}.npy" for k in ("val_x", "val_y", "cal_x")}
    if not all(p.exists() for p in f.values()):
        vy, vx = [], []
        for k, sinif in enumerate(IMAGENETTE):
            yol = sorted((VERI / "val" / sinif).glob("*.JPEG"))
            vx += yol
            vy += [IMAGENET_IDX[k]] * len(yol)
        ty = sorted(p for s in IMAGENETTE for p in (VERI / "train" / s).glob("*.JPEG"))
        rng = np.random.default_rng(0)
        cal = [ty[i] for i in rng.permutation(len(ty))[:256]]
        np.save(f["val_x"], goruntu_oku(vx))
        np.save(f["val_y"], np.array(vy))
        np.save(f["cal_x"], goruntu_oku(cal))
    return np.load(f["val_x"]), np.load(f["val_y"]), np.load(f["cal_x"])
