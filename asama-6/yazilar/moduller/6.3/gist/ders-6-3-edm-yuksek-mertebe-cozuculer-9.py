# ======================================================================
baslik("8. Diffusers zamanlayıcıları (CPU, ağ yok)")
try:
    import diffusers
    print("diffusers", diffusers.__version__)
    from diffusers import (EulerDiscreteScheduler, HeunDiscreteScheduler, DPMSolverMultistepScheduler,
                           DPMSolverSinglestepScheduler, DDIMScheduler, EDMEulerScheduler, EDMDPMSolverMultistepScheduler)
    cfg = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    sch = EulerDiscreteScheduler(**cfg, use_karras_sigmas=True)
    sch.set_timesteps(10)
    sg_d = sch.sigmas.numpy().astype(np.float64)
    tum = np.sqrt((1 - sch.alphas_cumprod.numpy()) / sch.alphas_cumprod.numpy())
    sg_k = karras(10, smin=float(tum[0]), smax=float(tum[-1]), rho=7.0)
    print(f"EulerDiscrete(use_karras_sigmas=True), 10 adım: sigma_min = {tum[0]:.6f}, sigma_max = {tum[-1]:.4f}")
    print("  zamanlayıcı sigma:", np.array2string(sg_d, precision=5, suppress_small=True))
    print("  makale (5)       :", np.array2string(sg_k, precision=5, suppress_small=True))
    print(f"  max bağıl fark (son 0 hariç) = {np.abs(sg_d[:-1] / sg_k - 1).max():.2e}")
    sch2 = EulerDiscreteScheduler(**cfg)
    sch2.set_timesteps(10)
    print("  Karras'sız (aralıklı) sigma:", np.array2string(sch2.sigmas.numpy().astype(np.float64), precision=4, suppress_small=True))
    e = EDMEulerScheduler(sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, rho=7.0)
    e.set_timesteps(10)
    sg_e = e.sigmas.numpy().astype(np.float64)
    print(f"EDMEulerScheduler (sigma_data = 0,5, rho = 7), 10 adım: makale (5) ile max bağıl fark = {np.abs(sg_e[:-1] / karras(10) - 1).max():.2e}")
    import torch
    sig_t = torch.tensor(2.0)
    smp = torch.ones(1, 1, 1, 1)
    print(f"  c_in(2) = {e.precondition_inputs(smp, sig_t).item():.6f} (elle {1 / math.sqrt(2 ** 2 + 0.5 ** 2):.6f}); c_noise(2) = {float(e.precondition_noise(sig_t)):.6f} (elle {0.25 * math.log(2):.6f})")
    for sinif, kw in ((EulerDiscreteScheduler, {}), (HeunDiscreteScheduler, {}),
                      (DPMSolverMultistepScheduler, {"algorithm_type": "dpmsolver++", "solver_order": 2}),
                      (DPMSolverSinglestepScheduler, {"solver_order": 2}), (DDIMScheduler, {})):
        s_ = sinif(**cfg, **kw)
        s_.set_timesteps(10)
        print(f"  {sinif.__name__:<30} {str(kw):<55} zaman adımı sayısı {len(s_.timesteps)}")
except Exception as ex:
    print("diffusers denetimi çalışmadı:", type(ex).__name__, str(ex)[:200])
