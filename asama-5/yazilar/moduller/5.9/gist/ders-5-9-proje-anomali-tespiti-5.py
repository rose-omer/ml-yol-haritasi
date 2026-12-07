    def baglan(kaynak, hedef):
        hedef.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(kaynak, hedef)
        except OSError:
            shutil.copy2(kaynak, hedef)

    print(f"anomalib {anomalib.__version__}; Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9); post_processor ve evaluator kapalı (ham skor)")
    for n in NLER:
        kok = GECICI / f"n{n}"
        if kok.exists():
            shutil.rmtree(kok)
        b = kok / "bottle"
        for i in PERM[0][:n]:
            baglan(egit_yol[i], b / "train" / "good" / egit_yol[i].name)
        for p in test_yol:
            baglan(p, b / "test" / p.parent.name / p.name)
            if p.parent.name != "good":
                m = VERI / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
                baglan(m, b / "ground_truth" / p.parent.name / m.name)
        seed_everything(0, verbose=False)
        dm = MVTecAD(root=kok, category="bottle", train_batch_size=16, eval_batch_size=16, num_workers=0)
        mdl = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), pre_trained=True, coreset_sampling_ratio=0.1,
                        num_neighbors=9, post_processor=False, evaluator=False, visualizer=False)
        eng = Engine(default_root_dir=str(GECICI / "kayit"), accelerator="gpu", devices=1, logger=False,
                     enable_progress_bar=False, enable_model_summary=False)
        tt = time.time(); eng.fit(model=mdl, datamodule=dm); t_fit = time.time() - tt
        dm.setup("test")
        tt = time.time(); out = eng.predict(model=mdl, dataloaders=dm.test_dataloader()); t_pred = time.time() - tt
        sg = np.zeros(len(test_yol), np.float32); Hh = torch.zeros(len(test_yol), BOY, BOY)
        say = 0
        anahtar = {a: i for i, a in enumerate(ad)}
        for bt in out:
            for j, yol in enumerate(bt.image_path):
                k = anahtar[f"{Path(yol).parent.name}/{Path(yol).name}"]
                sg[k] = float(bt.pred_score[j]); Hh[k] = bt.anomaly_map[j].reshape(BOY, BOY).float().cpu(); say += 1
        assert say == len(test_yol), say
        r = olc(sg, Hh.to(cihaz))
        mb = tuple(mdl.model.memory_bank.shape)
        r.update(banka=mb[0], mib=mb[0] * mb[1] * 4 / 2**20, fit=t_fit, ms=t_pred / len(test_yol) * 1000)
        ANOM[n] = r
        ANOM[(n, "H")] = Hh; ANOM[(n, "sg")] = sg
        print(f"  n={n:3d}: banka {mb}, {r['mib']:.1f} MiB, eğitim (Lightning dahil) {t_fit:.1f} s, çıkarım (veri yükleme dahil) {r['ms']:.1f} ms/görüntü | görüntü AUROC {r['auc_i']:.4f} F1 {r['f1_i']:.4f} (YA {r['ya']}/14, KA {r['ka']}/44) | piksel AUROC {r['auc_p']:.4f} F1 {r['f1_p']:.4f} (test-en-iyi {r['f1_p_orak']:.4f})", flush=True)
        del eng, mdl, dm, out
