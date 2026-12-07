def padim_oznitelik(FE_):
    z = yama_ozniteligi(FE_, ["l2", "l3"], 1, None)       # (N,h,w,1536), komşuluk ortalaması yok
    return z
Zp = padim_oznitelik(FE); Zpq = padim_oznitelik(FT)
kan = torch.from_numpy(np.random.default_rng(0).choice(Zp.shape[-1], 100, replace=False)).to(cihaz)
Zp = Zp[..., kan].reshape(len(Zp), -1, 100); Zpq = Zpq[..., kan].reshape(len(Zpq), -1, 100)    # (N,hw,100)
mu = Zp.mean(0)                                               # (hw,100)
xc = (Zp - mu).permute(1, 0, 2)                               # (hw,N,100)
cov = xc.transpose(1, 2) @ xc / (len(Zp) - 1) + 0.01 * torch.eye(100, device=cihaz)
icov = torch.linalg.inv(cov)
dq = (Zpq - mu).permute(1, 0, 2)                              # (hw,83,100)
maha = torch.sqrt(torch.einsum("pnd,pde,pne->pn", dq, icov, dq).clamp_min(0)).T   # (83,hw)
hr = harita_olustur(maha, H0, W0, 224)
sg_p = maha.max(1).values.cpu().numpy()
