# --- 1. Üç maske (satır 84-101) ---
def dikkat_maskeleri(K, T):
    """[sorgular; metin] dizisi için üç öz-dikkat maskesi. True: i. konum j. konuma bakabilir.

    Satır = bakan konum (sorgu ya da metin), sütun = bakılan konum.
    İlk K konum öğrenilebilir sorgulardır, sonraki T konum metin token'larıdır.
    """
    n = K + T
    q = torch.zeros(n, dtype=torch.bool)
    q[:K] = True                                    # sorgu konumları
    t = ~q                                          # metin konumları
    # ITC: tek kipli. Sorgu yalnız sorguya, metin yalnız metne bakar.
    tek_kipli = (q[:, None] & q[None, :]) | (t[:, None] & t[None, :])
    # ITM: iki yönlü. Herkes herkese bakar.
    iki_yonlu = torch.ones(n, n, dtype=torch.bool)
    # ITG: çok kipli nedensel. Sorgu yalnız sorguya; metin bütün sorgulara ve kendinden öncekilere.
    nedensel_metin = torch.tril(torch.ones(n, n, dtype=torch.bool))
    nedensel = (q[:, None] & q[None, :]) | (t[:, None] & q[None, :]) | (t[:, None] & t[None, :] & nedensel_metin)
    return {"tek_kipli (ITC)": tek_kipli, "iki_yonlu (ITM)": iki_yonlu, "nedensel (ITG)": nedensel}

# --- 2. Küçük Q-Former katmanı (satır 145-171) ---
class MiniQFormerKatman(nn.Module):
    """Ortak öz-dikkat + (yalnız sorgular için) çapraz dikkat + iki ayrı FFN (sorgu ve metin)."""

    def __init__(self, d, h, capraz):
        super().__init__()
        self.h = h
        self.oz = nn.MultiheadAttention(d, h, batch_first=True, dtype=torch.float64)
        self.capraz = nn.MultiheadAttention(d, h, batch_first=True, dtype=torch.float64) if capraz else None
        self.ffn_sorgu = nn.Sequential(nn.Linear(d, 4 * d, dtype=torch.float64), nn.GELU(),
                                       nn.Linear(4 * d, d, dtype=torch.float64))
        self.ffn_metin = nn.Sequential(nn.Linear(d, 4 * d, dtype=torch.float64), nn.GELU(),
                                       nn.Linear(4 * d, d, dtype=torch.float64))
        self.n1 = nn.LayerNorm(d, dtype=torch.float64)
        self.n2 = nn.LayerNorm(d, dtype=torch.float64)
        self.n3 = nn.LayerNorm(d, dtype=torch.float64)

    def forward(self, x, X_goruntu, izin, K):
        # nn.MultiheadAttention'da attn_mask=True "bakamaz" demektir; bizim maskemizin tersi.
        a, _ = self.oz(self.n1(x), self.n1(x), self.n1(x), attn_mask=~izin)
        x = x + a
        q, t = x[:, :K], x[:, K:]
        if self.capraz is not None and K > 0:
            c, _ = self.capraz(self.n2(q), X_goruntu, X_goruntu)   # sorgu: Q-Former, anahtar/değer: görüntü
            q = q + c
        q = q + self.ffn_sorgu(self.n3(q))
        t = t + self.ffn_metin(self.n3(t))
        return torch.cat([q, t], dim=1)

# --- 2. Sızıntı denetimi (çekirdek) (satır 205-218) ---
goruntu_b = goruntu + torch.randn_like(goruntu)
mk = dikkat_maskeleri(Kq, Tq)
with torch.no_grad():
    for ad, izin in mk.items():
        y0 = mq(goruntu, metin, izin)
        y_t = mq(goruntu, metin_b, izin)                    # metin değişti
        y_g = mq(goruntu_b, metin, izin)                    # görüntü değişti
        d_sorgu_metin = (y0[:, :Kq] - y_t[:, :Kq]).abs().max().item()
        d_metin_gor = (y0[:, Kq:] - y_g[:, Kq:]).abs().max().item()
        d_onceki = (y0[:, Kq:Kq + 3] - y_t[:, Kq:Kq + 3]).abs().max().item()   # T1..T3
        print(f"[{ad}] T4 değişince sorgu çıktısı farkı {d_sorgu_metin:.3e}; "
              f"T1..T3 farkı {d_onceki:.3e}; görüntü değişince metin çıktısı farkı {d_metin_gor:.3e}")
        if ad.startswith("tek"):
            denetle("  ITC: metin sorgulara sızmıyor", d_sorgu_metin, 1e-12)

# --- 3a. ITC: sorgular üzerinde max (satır 245-272) ---
sorgu_ben = torch.einsum("ikd,jd->ijk", Z, Y)          # [görüntü i, metin j, sorgu k]
print("sorgu-metin benzerlikleri z_ik . y_j:")
for i in range(2):
    for j in range(2):
        print(f"  görüntü {i + 1}, metin {j + 1}: {sorgu_ben[i, j].tolist()}")
S, argmax_k = sorgu_ben.max(dim=2)
print("S = max_k (görüntü x metin):", S.detach().tolist(), " seçilen sorgu (1'den):", (argmax_k + 1).tolist())
logit = t_olcek * S
hedef = torch.arange(2)
l_i2t = F.cross_entropy(logit, hedef, reduction="none")
l_t2i = F.cross_entropy(logit.t(), hedef, reduction="none")
L_itc = (l_i2t.mean() + l_t2i.mean()) / 2
print(f"görüntü->metin satır kayıpları: {[round(v, 6) for v in l_i2t.tolist()]}  ortalama {l_i2t.mean().item():.6f}")
print(f"metin->görüntü sütun kayıpları: {[round(v, 6) for v in l_t2i.tolist()]}  ortalama {l_t2i.mean().item():.6f}")
print(f"L_ITC = {L_itc.item():.6f}")
el_itc = 0.5 * (0.5 * (math.log1p(math.exp(-1.6)) + math.log1p(math.exp(-4.0)))
                + 0.5 * (math.log1p(math.exp(-3.6)) + math.log1p(math.exp(-2.0))))
denetle("elle formül ile fark", abs(L_itc.item() - el_itc), 1e-12)
L_itc.backward()
print("dL/dZ (görüntü 1):", [[round(v, 6) for v in r] for r in Z.grad[0].tolist()])
print("dL/dZ (görüntü 2):", [[round(v, 6) for v in r] for r in Z.grad[1].tolist()])
secilmeyen = []
for i in range(2):
    for k in range(2):
        if k not in argmax_k[i].tolist():
            secilmeyen.append(Z.grad[i, k].abs().max().item())
print(f"hiçbir metin için seçilmeyen sorgu sayısı: {len(secilmeyen)}")
denetle("seçilmeyen sorguların gradyanı (max yalnız kazanana geçer)", max(secilmeyen), 0.0)

# --- 4. Parametre sayımı (satır 380-390) ---
def say(mod):
    return sum(p.numel() for p in mod.parameters())


n_vit = say(model.vision_model)
n_qf = say(model.qformer)
n_sorgu = model.query_tokens.numel()
n_izd = say(model.language_projection)
with torch.device("meta"):
    n_lm = say(OPTForCausalLM(tc))              # 4-bit tensörler paketli sayılır; tam sayıyı meta modelden al
egitilen = n_qf + n_sorgu + n_izd

# --- 4. Elle hesap ve get_image_features (satır 407-415) ---
with torch.no_grad():
    pv = girdi.pixel_values.to(aygit, torch.float16)
    X = model.vision_model(pixel_values=pv).last_hidden_state
    Q = model.query_tokens.expand(1, -1, -1)
    Zq = model.qformer(query_embeds=Q, encoder_hidden_states=X,
                       encoder_attention_mask=torch.ones(X.shape[:2], dtype=torch.long, device=aygit)
                       ).last_hidden_state
    H = model.language_projection(Zq.to(torch.float16))
    hazir = model.get_image_features(pixel_values=pv).pooler_output

# --- 5. Üretim işlevi (satır 440-449) ---
def uret(resim, istem=None, isin=1, uzunluk_cezasi=1.0, en_cok=30):
    g = islemci(images=resim, text=istem or "", return_tensors="pt")      # boş istem: yalnız 32 yer tutucu + BOS
    g = {k: (v.to(aygit, torch.float16) if v.dtype == torch.float32 else v.to(aygit)) for k, v in g.items()}
    n = g["input_ids"].shape[1]
    with torch.no_grad():
        cikti = model.generate(**g, max_new_tokens=en_cok, num_beams=isin, length_penalty=uzunluk_cezasi,
                               do_sample=False)
    if cikti.shape[1] > n and torch.equal(cikti[0, :n], g["input_ids"][0]):
        cikti = cikti[:, n:]                                       # istemi at, yalnız yeni token'lar
    return islemci.batch_decode(cikti, skip_special_tokens=True)[0].strip()

# --- 6a. KV önbellek ve FLOP (satır 503-508) ---
kv_token = 2 * M_lm * d_lm * 2                         # K ve V, her katman, d boyut, 2 bayt
print(f"KV önbellek / token = 2 * M * d * 2 bayt = 2*{M_lm}*{d_lm}*2 = {kv_token:,} bayt = {kv_token / 2**20:.4f} MiB")
for ad, n in [("BLIP-2 sorguları", 32), ("ViT-g yamaları doğrudan (256+1)", yama + 1),
              ("ViT-L/14 336 piksel (24x24)", 576)]:
    print(f"  {ad:34s}: {n:4d} token, KV {n * kv_token / 2**20:7.2f} MiB, ön doldurma ~2N*n = "
          f"{2 * n_lm * n / 1e12:.3f} TFLOP")
