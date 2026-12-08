anomalib_sonuc = None
try:
    import logging, warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    import anomalib
    from lightning.pytorch import seed_everything
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    seed_everything(0, verbose=False)
    dm = MVTecAD(root=VERI.parent, category="bottle", train_batch_size=16, eval_batch_size=16, num_workers=0)
    mdl = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), pre_trained=True, coreset_sampling_ratio=0.1, num_neighbors=9)
    eng = Engine(default_root_dir=str(CIKTI / "0040_anomalib"), accelerator="gpu", devices=1, logger=False, enable_progress_bar=False, enable_model_summary=False)
    tt = time.time(); eng.fit(model=mdl, datamodule=dm); t_fit = time.time() - tt
    tt = time.time(); res = eng.test(model=mdl, datamodule=dm, verbose=False); t_test = time.time() - tt
    anomalib_sonuc = res[0]
    print(f"anomalib {anomalib.__version__} Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9): bellek bankası {tuple(mdl.model.memory_bank.shape)}")
    print("  " + ", ".join(f"{k} {v:.4f}" for k, v in anomalib_sonuc.items()))
    print(f"  eğitim (Lightning dahil) {t_fit:.1f} s; test turu {t_test:.1f} s")
except Exception as e:                                                      # noqa
    print("anomalib çalıştırılamadı:", type(e).__name__, str(e)[:300])
