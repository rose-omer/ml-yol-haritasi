class CRNN(nn.Module):
    """CNN (yükseklik 32 -> 1) + çift yönlü LSTM + doğrusal; T = W / 4 (CRNN, Şekil 1)."""

    def __init__(self, c, gizli=128):
        super().__init__()

        def blok(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.cnn = nn.Sequential(*blok(1, 64), nn.MaxPool2d(2, 2), *blok(64, 128), nn.MaxPool2d(2, 2),
                                 *blok(128, 256), *blok(256, 256), nn.MaxPool2d((2, 1), (2, 1)),
                                 *blok(256, 256), nn.MaxPool2d((4, 1), (4, 1)))
        self.rnn = nn.LSTM(256, gizli, num_layers=2, bidirectional=True, batch_first=True)
        self.cikis = nn.Linear(2 * gizli, c)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).transpose(1, 2)        # (B, T, 256)
        f, _ = self.rnn(f)
        return self.cikis(f)                               # (B, T, C) logit

def egit(adim=3500, tohum=37):
    torch.manual_seed(tohum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    Xtr, Ytr = veri_uret(24000, SOZ_A, FONT_EGITIM, tohum, guc=1.0)
    model = CRNN(C_SAYI).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"CRNN parametre: {n_par:,}; eğitim {len(Xtr)} satır, yazı tipleri: {len(FONT_EGITIM)}; T = {320 // 4}; sınıf sayısı {C_SAYI}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=adim, pct_start=0.15)
    rng = np.random.default_rng(tohum)
    Xg = torch.tensor(Xtr, device=DEV)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    for adim_i in range(adim):
        model.train()
        idx = rng.integers(0, len(Xtr), 64)
        x = Xg[idx].float().unsqueeze(1) / 255.0
        x = x + torch.randn_like(x) * 0.03 * float(rng.random())
        hedef = [[A2I[c] for c in Ytr[i]] for i in idx]
        flat = torch.tensor([c for h in hedef for c in h], dtype=torch.long)
        uz = torch.tensor([len(h) for h in hedef], dtype=torch.long)
        lg = model((x - 0.5) / 0.5)
        lp = F.log_softmax(lg, dim=2).transpose(0, 1).cpu()      # CPU'da CTC: belirlenimci geri geçiş
        kayip = ctc(lp, flat, torch.full((64,), lg.shape[1], dtype=torch.long), uz)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        if adim_i % 500 == 0 or adim_i == adim - 1:
            print(f"  adım {adim_i:4d}  CTC kayıp {kayip.item():.4f}")
    return model
