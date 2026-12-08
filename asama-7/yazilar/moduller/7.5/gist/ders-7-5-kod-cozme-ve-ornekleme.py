def isle(logit, T=1.0, top_k=None, top_p=None, min_p=None):
    """logit (..., V) -> olasılık (..., V). Sıra: sıcaklık, softmax, top-k, top-p, min-p, yeniden normalleştir.
    top-p: azalan sırada, 'kendinden önceki birikimli kütle < p' olan her token kümede (en küçük küme, kütle >= p)."""
    p = torch.softmax(logit.double() / T, dim=-1)
    tut = torch.ones_like(p, dtype=torch.bool)
    sirali, idx = p.sort(dim=-1, descending=True)
    if top_k is not None:
        sira = torch.arange(p.size(-1), device=p.device).expand_as(p)
        tut &= torch.zeros_like(tut).scatter(-1, idx, sira < top_k)
    if top_p is not None:
        onceki = sirali.cumsum(-1) - sirali
        tut &= torch.zeros_like(tut).scatter(-1, idx, onceki < top_p)
    if min_p is not None:
        tut &= p >= min_p * sirali[..., :1]
    p = p * tut
    return p / p.sum(-1, keepdim=True)


def ceza_uygula(logit, gecmis, tekrar=1.0, frekans=0.0, varlik=0.0):
    """logit (B, V); gecmis (B, L) id. frekans: logit - c_f * sayı; varlık: logit - c_p * [sayı > 0];
    tekrar (HF/CTRL tanımı): görülen token için logit > 0 ise / theta, değilse * theta."""
    sayi = torch.zeros_like(logit).scatter_add_(1, gecmis, torch.ones_like(gecmis, dtype=logit.dtype))
    var = (sayi > 0)
    cikti = logit - frekans * sayi - varlik * var.to(logit.dtype)
    if tekrar != 1.0:
        cikti = torch.where(var, torch.where(cikti > 0, cikti / tekrar, cikti * tekrar), cikti)
    return cikti


def uret(model, ids, n, mod="ornekle", T=1.0, top_k=None, top_p=None, min_p=None, ceza=None, gen=None):
    """ids (B, L) -> (B, L+n). KV önbelleksiz (Ders 0013'te eklenir). mod: 'greedy' ya da 'ornekle'."""
    for _ in range(n):
        logit = sonraki_logit(model, ids)
        if ceza:
            logit = ceza_uygula(logit, ids, **ceza)
        if mod == "greedy":
            sonraki = logit.argmax(-1, keepdim=True)
        else:
            sonraki = torch.multinomial(isle(logit, T, top_k, top_p, min_p).float(), 1, generator=gen)
        ids = torch.cat([ids, sonraki], dim=1)
    return ids


def isin_ara(model, ids, n, b):
    """Işın araması, tek istem. ids (1, L). Model EOS bilmez: bütün adaylar aynı uzunlukta biter (n yeni token).
    Döner: (en iyi dizi, toplam log olasılık)."""
    diziler, puan = ids, torch.zeros(1, device=ids.device, dtype=torch.float64)
    for _ in range(n):
        logp = torch.log_softmax(sonraki_logit(model, diziler), -1).double()       # (b', V)
        V = logp.size(-1)
        aday = (puan[:, None] + logp).view(-1)
        puan, idx = aday.topk(min(b, aday.numel()))
        diziler = torch.cat([diziler[idx // V], (idx % V)[:, None]], dim=1)
    en = int(puan.argmax())
    return diziler[en:en + 1], float(puan[en])


def spek_adim(q_fn, p_fn, onek, gamma, rng):
    """Leviathan ve ark. Algoritma 1 (2211.17192 §2.3). q_fn(önek) -> (V,) ; p_fn(önek, tahminler) -> gamma+1 vektör.
    Döner: (yeni token'lar, kabul edilen n, reddedildi mi)."""
    tahmin, qs = [], []
    for _ in range(gamma):
        q = q_fn(onek + tahmin)
        tahmin.append(ornekle_np(q, rng))
        qs.append(q)
    ps = p_fn(onek, tahmin)
    n = gamma
    for i in range(gamma):
        if rng.random() > ps[i][tahmin[i]] / qs[i][tahmin[i]]:        # r_i > p_i(x)/q_i(x): reddet
            n = i
            break
    if n < gamma:
        rez = np.maximum(ps[n] - qs[n], 0.0)
        t = ornekle_np(rez / rez.sum(), rng)
    else:
        t = ornekle_np(ps[gamma], rng)
    return tahmin[:n] + [t], n, n < gamma


def spek_uret(q_fn, p_fn, onek, n_yeni, gamma, rng, sayac=None):
    cikti = list(onek)
    while len(cikti) - len(onek) < n_yeni:
        yeni, n, red = spek_adim(q_fn, p_fn, cikti, gamma, rng)
        cikti += yeni
        if sayac is not None:
            sayac["iter"] += 1
            sayac["token"] += len(yeni)
            sayac["kabul"] += n
            sayac["deneme"] += n + int(red)
    return cikti[:len(onek) + n_yeni]


# --- bolum_kisitli içinden: DFA ve izinli-token tablosu ---
L1, L2 = '{"ad":"', '","n":'
n1, n2, K, D = len(L1), len(L2), 8, 3          # ad en çok K harf, n en çok D rakam
# durumlar: 0..n1-1 L1 ilerleme | n1+i (i=0..K): i harf yazıldı | L2_BAS.. L2 ilerleme | R0+i (i=0..D): i rakam yazıldı | SON
L2_BAS = n1 + K + 1                # L2'nin 1 karakteri eşleşti
R0 = L2_BAS + (n2 - 1)             # L2 tamam, ilk rakam bekler
SON = R0 + D + 1
NS = SON + 1
harf = lambda c: c.isascii() and c.isalpha()  # noqa: E731
rakam = lambda c: c.isascii() and c.isdigit()  # noqa: E731

def gecis(s, c):
    if s < n1:
        return s + 1 if c == L1[s] else -1
    if s <= n1 + K:
        i = s - n1
        if harf(c) and i < K:
            return s + 1
        return L2_BAS if (i >= 1 and c == L2[0]) else -1
    if s < R0:
        return s + 1 if c == L2[s - L2_BAS + 1] else -1
    if s <= R0 + D:
        i = s - R0
        if rakam(c) and i < D and not (i == 0 and c == "0"):     # JSON'da öndeki sıfır yok
            return s + 1
        return SON if (i >= 1 and c == "}") else -1
    return -1

V = g.CFG["V"]
dizgeler = []
for i in range(V):
    try:
        dizgeler.append(tok.decode_bayt([i]).decode("ascii"))
    except UnicodeDecodeError:
        dizgeler.append(None)
nxt = torch.full((NS, V), -1, dtype=torch.long)
for s in range(NS):
    for i, d in enumerate(dizgeler):
        if not d:
            continue
        c_s = s
        for c in d:
            c_s = gecis(c_s, c)
            if c_s < 0:
                break
        nxt[s, i] = c_s
izinli = (nxt >= 0).sum(1)
print(f"durum sayısı {NS}; ASCII token sayısı {sum(d is not None for d in dizgeler)} / {V}")
print(f"izinli token sayısı: başlangıç {int(izinli[0])}; ilk harf {int(izinli[n1])}; harf döngüsü {int(izinli[n1 + 1])}; sekizinci harftan sonra {int(izinli[n1 + K])}; "
      f"ilk rakam {int(izinli[R0])}; rakam döngüsü {int(izinli[R0 + 1])}; üçüncü rakamdan sonra {int(izinli[R0 + D])}")
