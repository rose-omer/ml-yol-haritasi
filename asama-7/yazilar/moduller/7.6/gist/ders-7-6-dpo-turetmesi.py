"""Ders 0022 — DPO: doğrudan tercih optimizasyonunun türetmesi.

Bölüm A (CPU, float64): KL düzenlileştirilmiş amacın kapalı biçimli en iyi politikası (Gibbs),
Z(x)'in sadeleşmesi, DPO kaybı ve gradyanı (autograd ile), dizi log olasılığı ve istem maskesi.
Bölüm B (GPU): Qwen2.5-0.5B-Instruct + LoRA, UltraFeedback ikili tercih verisinin kısa bir
alt kümesinde DPO'yu sıfırdan yazılmış kayıpla eğitir; referans log olasılıkları önceden hesaplanır;
örtük ödül doğruluğu eğrisi, beta taraması, uzunluk yanlılığı ölçümü.
Bölüm C (GPU): aynı batch'te TRL DPOTrainer'ın kaybı ile sayısal karşılaştırma.

Çalıştırma:
  Bölüm A (GPU gerekmez):  python asama-7/kod/0022_dpo.py A
  Hepsi (GPU kapısıyla):   python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 \
                             asama-7/kod/0022_dpo.py > asama-7/kod/cikti/0022_cikti.txt
Tohum sabit; tek çalıştırma < 10 dk.
"""
import math
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
GECICI = KOD / "tmp0022"
CIKTI.mkdir(exist_ok=True)
SEED = 0
TUR = sys.argv[1] if len(sys.argv) > 1 else "ABC"


def baslik(s):
    print(f"\n=== {s} ===")


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


# ================================================================ A. Matematik
def a_bolumu():
    torch.set_default_dtype(torch.float64)
    g = torch.Generator().manual_seed(SEED)

    # ---------------------------------------------------------------- A1
    baslik("A1. KL düzenlileştirilmiş amacın en iyisi: pi* = pi_ref exp(r/beta) / Z (DPO denklem 4, Ek A.1)")
    ref = torch.tensor([0.5, 0.3, 0.2])
    r = torch.tensor([0.0, 1.0, 2.0])

    def amac(pi, beta):
        """J(pi) = E_pi[r] - beta KL(pi || pi_ref)  (denklem 3 / 11)."""
        return (pi * r).sum() - beta * (pi * (pi / ref).log()).sum()

    def optimum(beta):
        w = ref * torch.exp(r / beta)
        z = w.sum()
        return w / z, z

    print("pi_ref =", [round(v, 4) for v in ref.tolist()], " r =", r.tolist())
    for beta in (2.0, 1.0, 0.5, 0.1):
        pis, z = optimum(beta)
        print(f"beta = {beta:<4}: Z = {z.item():.4f}, ln Z = {z.log().item():.4f}, "
              f"pi* = {[round(v, 4) for v in pis.tolist()]}, J(pi*) = {amac(pis, beta).item():.4f}, "
              f"beta ln Z = {beta * z.log().item():.4f}")
    beta = 1.0
    pis, z = optimum(beta)
    # (13)-(14): J(pi) = beta ln Z - beta KL(pi || pi*) her pi için
    enb = 0.0
    for _ in range(5):
        pi = torch.distributions.Dirichlet(torch.ones(3)).sample()
        sag = beta * z.log() - beta * (pi * (pi / pis).log()).sum()
        enb = max(enb, abs((amac(pi, beta) - sag).item()))
    print(f"J(pi) = beta ln Z - beta KL(pi || pi*): 5 rastgele pi için en büyük fark {enb:.2e}")
    kontrol("denklem (13)-(14) özdeşliği (1e-12)", enb < 1e-12)
    # 20000 rastgele dağılım pi* değerini aşamaz (Gibbs)
    pis_list = torch.distributions.Dirichlet(torch.ones(3) * 0.7).sample((20000,))
    degerler = (pis_list * r).sum(1) - beta * (pis_list * (pis_list / ref).log()).sum(1)
    print(f"20000 rastgele pi: en yüksek J = {degerler.max().item():.4f} <= J(pi*) = {amac(pis, beta).item():.4f}")
    kontrol("pi* en büyük J'yi verir (Gibbs eşitsizliği)", degerler.max().item() <= amac(pis, beta).item() + 1e-12)
    # sayısal eniyileme: logit üzerinde gradyan çıkışı pi*'a varır
    th = torch.zeros(3, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.05)
    for _ in range(1500):
        opt.zero_grad()
        (-amac(torch.softmax(th, 0), beta)).backward()
        opt.step()
    fark = (torch.softmax(th, 0) - pis).abs().max().item()
    print(f"1500 Adam adımı sonunda pi = {[round(v, 4) for v in torch.softmax(th, 0).tolist()]}, "
          f"pi*'dan en büyük sapma {fark:.1e}")
    kontrol("sayısal eniyileme pi*'a yakınsar (1e-4)", fark < 1e-4)

    # ---------------------------------------------------------------- A2
    baslik("A2. Ödülün politikayla ifadesi ve Z'nin sadeleşmesi (denklem 5, 6; Ek A.2, denklem 16-17)")
    rhat = beta * (pis / ref).log()
    lnz = z.log().item()
    print(f"r_hat = beta ln(pi*/pi_ref) = {[round(v, 4) for v in rhat.tolist()]}")
    print(f"r_hat + beta ln Z           = {[round(v, 4) for v in (rhat + beta * lnz).tolist()]}   (r = {r.tolist()})")
    kontrol("r = beta ln(pi*/pi_ref) + beta ln Z  (denklem 5, 1e-12)", (rhat + beta * lnz - r).abs().max().item() < 1e-12)
    enb = 0.0
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            p_r = sig((r[i] - r[j]).item())
            p_pi = sig((rhat[i] - rhat[j]).item())
            enb = max(enb, abs(p_r - p_pi))
    print(f"P(y3 > y1): ödülle sigmoid(r3 - r1) = {sig(2.0):.4f}; politikayla sigmoid(r_hat3 - r_hat1) = "
          f"{sig((rhat[2] - rhat[0]).item()):.4f}; 6 çiftte en büyük fark {enb:.1e}")
    kontrol("Bradley-Terry olasılığı Z olmadan aynı (denklem 6)", enb < 1e-12)
    # Lemma 1-2: r + f(x) aynı pi*'ı ve aynı tercihi verir
    for c in (+5.0, -3.0):
        w = ref * torch.exp((r + c) / beta)
        print(f"  r + ({c:+.1f}) için pi* = {[round(v, 4) for v in (w / w.sum()).tolist()]}")
    kontrol("ödüle sabit eklemek pi*'ı değiştirmez (Lemma 2)",
            ((ref * torch.exp((r + 5.0) / beta)) / (ref * torch.exp((r + 5.0) / beta)).sum() - pis).abs().max().item() < 1e-12)
    # Teorem 1 izdüşümü (8): f(r) = r - beta ln Z = beta ln(pi*/pi_ref)
    print(f"izdüşüm f(r) = r - beta ln Z = {[round(v, 4) for v in (r - beta * lnz).tolist()]}")
    kontrol("izdüşüm (denklem 8) = beta ln(pi*/pi_ref)", (r - beta * lnz - rhat).abs().max().item() < 1e-12)

    # ---------------------------------------------------------------- A3
    baslik("A3. Elle örnek: token log olasılıklarından DPO kaybı (denklem 7), istem maskesi dahil")
    # her dizi: istem (3 token) + yanıt. Istem log olasılıkları iki yanıtta da aynıdır.
    ist_pi = [-2.0, -1.5, -0.5]
    ist_ref = [-2.2, -1.4, -0.6]
    w_pi, w_ref = [-1.2, -0.8, -2.0], [-1.5, -1.0, -2.1]
    l_pi, l_ref = [-1.9, -1.1, -2.5, -1.7], [-1.6, -1.2, -2.2, -1.3]
    b = 0.1
    sw_pi, sw_ref, sl_pi, sl_ref = sum(w_pi), sum(w_ref), sum(l_pi), sum(l_ref)
    print(f"ln pi(yw|x) = {sw_pi:.1f}, ln pi_ref(yw|x) = {sw_ref:.1f}; ln pi(yl|x) = {sl_pi:.1f}, ln pi_ref(yl|x) = {sl_ref:.1f}")
    rw, rl = b * (sw_pi - sw_ref), b * (sl_pi - sl_ref)
    marj = rw - rl
    print(f"beta = {b}: r_hat_w = {rw:.2f}, r_hat_l = {rl:.2f}, marj = {marj:.2f}")
    kayip = -math.log(sig(marj))
    print(f"sigmoid(marj) = {sig(marj):.4f}, kayıp = -ln sigmoid(marj) = {kayip:.4f}, ağırlık sigmoid(-marj) = {sig(-marj):.4f}")
    print(f"ağırlık x beta = {b * sig(-marj):.5f} (gradyan çarpanı)")
    # istem dahil edilirse: iki yanıtın toplamına aynı istem terimi eklenir, fark değişmez
    ist_fark = sum(ist_pi) - sum(ist_ref)
    rw2, rl2 = b * (sw_pi + sum(ist_pi) - sw_ref - sum(ist_ref)), b * (sl_pi + sum(ist_pi) - sl_ref - sum(ist_ref))
    print(f"istem dahil: r_hat_w = {rw2:.2f}, r_hat_l = {rl2:.2f}, marj = {rw2 - rl2:.2f} (örtük ödüller kayar, marj kaymaz; istem terimi {b * ist_fark:+.2f})")
    kontrol("istem terimi marjda sadeleşir", abs((rw2 - rl2) - marj) < 1e-12)
    # başlangıç: pi = pi_ref ise marj 0, kayıp ln 2
    print(f"pi = pi_ref iken kayıp = -ln sigmoid(0) = {-math.log(0.5):.4f} = ln 2 = {math.log(2):.4f}")

    # ---------------------------------------------------------------- A4
    baslik("A4. Gradyan: autograd ile -beta sigmoid(r_hat_l - r_hat_w) (grad ln pi(yw) - grad ln pi(yl)) (Ek A.4, denklem 21-22)")
    th = torch.tensor([0.3, -0.4, 0.9, 0.1], requires_grad=True)
    th_ref = torch.tensor([0.0, 0.2, -0.1, 0.5])
    yw, yl, bt = 2, 0, 0.5
    lp = torch.log_softmax(th, 0)
    lp_ref = torch.log_softmax(th_ref, 0)
    u = bt * (lp[yw] - lp_ref[yw]) - bt * (lp[yl] - lp_ref[yl])
    L = -F.logsigmoid(u)
    L.backward()
    pi = torch.softmax(th, 0).detach()
    ew, el = torch.eye(4)[yw] - pi, torch.eye(4)[yl] - pi              # grad_th ln pi(y) = e_y - pi
    rhw = bt * (lp[yw] - lp_ref[yw]).item()
    rhl = bt * (lp[yl] - lp_ref[yl]).item()
    agirlik = sig(rhl - rhw)
    elle = -bt * agirlik * (ew - el)
    print(f"marj u = {u.item():.6f}, kayıp {L.item():.6f}, ağırlık sigmoid(r_hat_l - r_hat_w) = {agirlik:.6f}")
    print("autograd :", [round(v, 6) for v in th.grad.tolist()])
    print("formül   :", [round(v, 6) for v in elle.tolist()])
    kontrol("DPO gradyan formülü autograd ile aynı (1e-12)", (th.grad - elle).abs().max().item() < 1e-12)
    print("gradyan toplamı (softmax kayma değişmezliği) =", f"{th.grad.sum().item():.1e}")

    # ---------------------------------------------------------------- A5
    baslik("A5. beta'nın rolü: ağırlık sigmoid(-beta g) ve kayıp, g = ln(pi/pi_ref)(yw) - ln(pi/pi_ref)(yl)")
    gler = (-20.0, -5.0, 0.0, 5.0, 20.0)
    print("g          " + "".join(f"{g:>10.1f}" for g in gler))
    for bb in (0.01, 0.1, 0.5, 1.0):
        print(f"agirlik b={bb:<4}" + "".join(f"{sig(-bb * g):>10.4f}" for g in gler))
    for bb in (0.01, 0.1, 0.5, 1.0):
        print(f"kayip   b={bb:<4}" + "".join(f"{-math.log(sig(bb * g)):>10.4f}" for g in gler))
    kontrol("g = 0 iken ağırlık 1/2 (beta'dan bağımsız)", all(abs(sig(-bb * 0.0) - 0.5) < 1e-15 and abs(-math.log(sig(bb * 0.0)) - math.log(2)) < 1e-15
                                                   for bb in (0.01, 0.1, 0.5, 1.0)))

    # ---------------------------------------------------------------- A6
    baslik("A6. Dizi log olasılığı = token log olasılıklarının toplamı; maskeleme (rastgele logitlerle)")
    V, T = 11, 7
    logits = torch.randn(2, T, V, generator=g)
    ids = torch.randint(0, V, (2, T), generator=g)
    maske = torch.tensor([[0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 0, 0]], dtype=torch.float64)   # 1 = yanıt token'ı
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)           # token t+1'in log olasılığı
    toplam = (lp * maske[:, 1:]).sum(1)
    el_ile = []
    for i in range(2):
        s = 0.0
        for t in range(1, T):
            if maske[i, t] == 1:
                p = torch.softmax(logits[i, t - 1], 0)[ids[i, t]]
                s += math.log(p.item())
        el_ile.append(s)
    print("vektörel :", [round(v, 6) for v in toplam.tolist()])
    print("döngüyle :", [round(v, 6) for v in el_ile])
    kontrol("maskeli toplam döngüyle aynı", max(abs(a - b2) for a, b2 in zip(toplam.tolist(), el_ile)) < 1e-12)

    # ---------------------------------------------------------------- Şekiller
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for bb, ren in zip((2.0, 1.0, 0.5, 0.1), ("#c2571a", "#1f5fbf", "#1a7f37", "#7a3fb5")):
        pp, _ = optimum(bb)
        ax[0].plot([0, 1, 2], pp.numpy(), "o-", color=ren, label=f"beta = {bb}")
    ax[0].plot([0, 1, 2], ref.numpy(), "k--", label="pi_ref")
    ax[0].set_xticks([0, 1, 2]); ax[0].set_xlabel("yanıt (r = 0, 1, 2)"); ax[0].set_ylabel("olasılık")
    ax[0].set_title("pi*: beta küçüldükçe ödülü kovalar"); ax[0].legend(fontsize=8)
    x = np.linspace(-6, 6, 400)
    ax[1].plot(x, 1 / (1 + np.exp(x)), color="#1f5fbf", label="sigmoid(-marj)")
    ax[1].plot(x, -np.log(1 / (1 + np.exp(-x))), color="#c2571a", label="kayıp -ln sigmoid(marj)")
    ax[1].axvline(0, color="gray", lw=0.6); ax[1].set_xlabel("marj = r_hat_w - r_hat_l"); ax[1].legend(fontsize=8)
    ax[1].set_title("kayıp ve gradyan ağırlığı")
    gg = np.linspace(-40, 40, 400)
    for bb, ren in zip((0.01, 0.1, 0.5), ("#7a3fb5", "#1a7f37", "#1f5fbf")):
        ax[2].plot(gg, bb / (1 + np.exp(bb * gg)), color=ren, label=f"beta = {bb}")
    ax[2].set_xlabel("g = log oran farkı (yw - yl)"); ax[2].set_ylabel("beta sigmoid(-beta g)")
    ax[2].set_title("gradyan çarpanı"); ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0022_optimum_ve_agirlik.png", dpi=130)
    plt.close(fig)
    torch.set_default_dtype(torch.float32)


# ================================================================ B. Qwen + LoRA + DPO
AD = "Qwen/Qwen2.5-0.5B-Instruct"
N_EGIT, N_TEST = 320, 100
MIKRO, BIRIKIM = 2, 4                      # etkin batch = 8 çift
ADIM = N_EGIT // (MIKRO * BIRIKIM)         # 40 adım, 1 epoch
LR = 2e-4


def veri_sec(tok, ds, n, uzun_sinir=128, ist_sinir=48):
    """Tek turlu, kısa çiftleri süz: istem <= 48, her yanıt <= 127 token (+ eos)."""
    cikti = []
    for ex in ds:
        if len(ex["chosen"]) != 2 or len(ex["rejected"]) != 2:
            continue
        u, c, rj = ex["chosen"][0]["content"], ex["chosen"][1]["content"], ex["rejected"][1]["content"]
        if c.strip() == rj.strip() or not c.strip() or not rj.strip():
            continue
        if len(u) > 400 or len(c) > 900 or len(rj) > 900:
            continue
        lu, lc, lr = (len(tok(s, add_special_tokens=False)["input_ids"]) for s in (u, c, rj))
        if lu <= ist_sinir and lc <= uzun_sinir - 1 and lr <= uzun_sinir - 1:
            cikti.append(dict(istem=u, secilen=c, reddedilen=rj, puan_s=ex["score_chosen"], puan_r=ex["score_rejected"]))
            if len(cikti) == n:
                break
    return cikti


def veri_hazirla(tok):
    from datasets import load_dataset
    baslik("B1. Veri: UltraFeedback ikili tercih (trl-lib/ultrafeedback_binarized), kısa çiftler")
    ham = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
    egit = veri_sec(tok, ham.select(range(0, 20000)), N_EGIT)
    test = veri_sec(tok, ham.select(range(20000, 40000)), N_TEST)
    print(f"eğitim çifti {len(egit)}, sınama çifti {len(test)}")
    for ad, d in (("eğitim", egit), ("sınama", test)):
        lc = np.array([len(tok(e["secilen"], add_special_tokens=False)["input_ids"]) for e in d])
        lr_ = np.array([len(tok(e["reddedilen"], add_special_tokens=False)["input_ids"]) for e in d])
        print(f"{ad}: seçilen ort. {lc.mean():.1f} token, reddedilen ort. {lr_.mean():.1f} token; "
              f"seçilen daha uzun olan çift oranı {np.mean(lc > lr_):.3f}; "
              f"'uzun olanı seç' kuralının doğruluğu {np.mean(lc > lr_) + 0.5 * np.mean(lc == lr_):.3f}")
    return egit, test


def tokenle(tok, ornek):
    """TRL ile aynı: istem = sohbet şablonu + üretim istemi; yanıt + eos; yanıt token'ları = completion_mask 1."""
    ist = tok.apply_chat_template([{"role": "user", "content": ornek["istem"]}], tokenize=False, add_generation_prompt=True)
    ids_i = tok(ist, add_special_tokens=False)["input_ids"]
    ids_c = tok(ist + ornek["secilen"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids_r = tok(ist + ornek["reddedilen"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    assert ids_c[:len(ids_i)] == ids_i and ids_r[:len(ids_i)] == ids_i, "istem sınırı token sınırında değil"
    return dict(prompt_ids=ids_i, chosen_ids=ids_c[len(ids_i):], rejected_ids=ids_r[len(ids_i):])


def batch_kur(tok, kayitlar, aygit="cuda"):
    """[seçilenler; reddedilenler] biçiminde sağa dolgulu batch. completion_mask: yanıt token'ı = 1."""
    seqs, mask = [], []
    for anahtar in ("chosen_ids", "rejected_ids"):
        for k in kayitlar:
            seqs.append(k["prompt_ids"] + k[anahtar])
            mask.append([0] * len(k["prompt_ids"]) + [1] * len(k[anahtar]))
    T = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (T - len(s)) for s in seqs])
    att = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs])
    cm = torch.tensor([m + [0] * (T - len(m)) for m in mask])
    return dict(input_ids=ids.to(aygit), attention_mask=att.to(aygit), completion_mask=cm.to(aygit))


def dizi_logp(model, b, istem_dahil=False):
    """Dizi log olasılığı: yanıt token'larının log olasılıkları toplamı (istem token'ları maskeli)."""
    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits[:, :-1].float()
    hedef = b["input_ids"][:, 1:]
    lp = logits.gather(-1, hedef[..., None]).squeeze(-1) - torch.logsumexp(logits, -1)
    m = b["attention_mask"][:, 1:].float() if istem_dahil else b["completion_mask"][:, 1:].float()
    return (lp * m).sum(1)


def dpo_kaybi(pi_w, pi_l, ref_w, ref_l, beta):
    """DPO kaybı (denklem 7). Girdi: dizi log olasılıkları. Çıktı: ortalama kayıp, r_hat_w, r_hat_l."""
    rw = beta * (pi_w - ref_w)
    rl = beta * (pi_l - ref_l)
    return -F.logsigmoid(rw - rl).mean(), rw.detach(), rl.detach()


@torch.no_grad()
def ref_logp_hesapla(model, tok, kayitlar, bs=4):
    """Referans log olasılıklarını bir kez hesapla (adaptör kapalı)."""
    model.eval()
    cw, cl = [], []
    for i in range(0, len(kayitlar), bs):
        b = batch_kur(tok, kayitlar[i:i + bs])
        with model.disable_adapter():
            lp = dizi_logp(model, b)
        n = lp.numel() // 2
        cw.append(lp[:n].cpu()); cl.append(lp[n:].cpu())
    return torch.cat(cw), torch.cat(cl)


@torch.no_grad()
def olc(model, tok, kayitlar, ref, beta, bs=4):
    model.eval()
    pw, pl = [], []
    for i in range(0, len(kayitlar), bs):
        b = batch_kur(tok, kayitlar[i:i + bs])
        lp = dizi_logp(model, b)
        n = lp.numel() // 2
        pw.append(lp[:n].cpu()); pl.append(lp[n:].cpu())
    pw, pl = torch.cat(pw), torch.cat(pl)
    kay, rw, rl = dpo_kaybi(pw, pl, ref[0], ref[1], beta)
    marj = rw - rl
    uz_s = torch.tensor([len(k["chosen_ids"]) for k in kayitlar])
    uz_r = torch.tensor([len(k["rejected_ids"]) for k in kayitlar])
    sec_uzun = uz_s > uz_r
    return dict(kayip=kay.item(), dogruluk=((marj > 0).float() + 0.5 * (marj == 0).float()).mean().item(), marj=marj.mean().item(),
                rw=rw.mean().item(), rl=rl.mean().item(),
                dw=(pw - ref[0]).mean().item(), dl=(pl - ref[1]).mean().item(),
                dog_uzun=(marj[sec_uzun] > 0).float().mean().item(), dog_kisa=(marj[~sec_uzun] > 0).float().mean().item(),
                n_uzun=int(sec_uzun.sum()), n_kisa=int((~sec_uzun).sum()))


@torch.no_grad()
def uret_uzunluk(model, tok, istemler, adaptor_acik, max_yeni=128):
    model.eval()
    tok.padding_side = "left"
    sab = []
    for i in range(0, len(istemler), 12):
        pr = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
              for u in istemler[i:i + 12]]
        enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        if adaptor_acik:
            cikis = model.generate(**enc, max_new_tokens=max_yeni, do_sample=False)
        else:
            with model.disable_adapter():
                cikis = model.generate(**enc, max_new_tokens=max_yeni, do_sample=False)
        for c in cikis[:, enc["input_ids"].shape[1]:]:
            ids = c.tolist()
            if tok.eos_token_id in ids:
                n, bitti = ids.index(tok.eos_token_id), True
            else:
                n, bitti = len(ids), False
            sab.append((n, bitti, tok.decode(ids[:n], skip_special_tokens=True)))
    tok.padding_side = "right"
    return sab


def model_yukle():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    torch.manual_seed(SEED)
    m = AutoModelForCausalLM.from_pretrained(AD, dtype=torch.bfloat16).to("cuda")
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    return get_peft_model(m, cfg)


def egit_kos(tok, egit_t, test_t, ref_e, ref_t, beta, ad):
    model = model_yukle()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    uyar = 5
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / uyar if s < uyar else max(0.0, 1 - s / ADIM))
    idx = list(range(len(egit_t)))
    random.Random(SEED).shuffle(idx)
    gunluk = []
    ilk = olc(model, tok, test_t, ref_t, beta)
    ref_ei = (ref_e[0][:100], ref_e[1][:100])
    ilk_e = olc(model, tok, egit_t[:100], ref_ei, beta)
    gunluk.append((0, ilk, float("nan"), float("nan"), ilk_e))
    t0 = time.time()
    for s in range(ADIM):
        model.train()
        opt.zero_grad(set_to_none=True)
        toplam_k, dog = 0.0, 0.0
        for a in range(BIRIKIM):
            sec = idx[(s * BIRIKIM + a) * MIKRO:(s * BIRIKIM + a + 1) * MIKRO]
            b = batch_kur(tok, [egit_t[i] for i in sec])
            lp = dizi_logp(model, b)
            n = lp.numel() // 2
            rw_ref = ref_e[0][sec].to("cuda"); rl_ref = ref_e[1][sec].to("cuda")
            kay, rw, rl = dpo_kaybi(lp[:n], lp[n:], rw_ref, rl_ref, beta)
            (kay / BIRIKIM).backward()
            toplam_k += kay.item() / BIRIKIM
            dog += (rw > rl).float().mean().item() / BIRIKIM
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if (s + 1) % 10 == 0:
            o = olc(model, tok, test_t, ref_t, beta)
            o_e = olc(model, tok, egit_t[:100], ref_ei, beta)
            gunluk.append((s + 1, o, toplam_k, dog, o_e))
            print(f"  [{ad}] adım {s + 1:>3}: eğitim kaybı {toplam_k:.4f}, eğitim doğruluğu {dog:.3f} | sınama kaybı {o['kayip']:.4f}, "
                  f"doğruluk {o['dogruluk']:.3f}, marj {o['marj']:.3f}, r_w {o['rw']:+.3f}, r_l {o['rl']:+.3f} | ilk 100 eğitim çiftinde doğruluk {o_e['dogruluk']:.3f}")
    print(f"  [{ad}] süre {time.time() - t0:.0f} sn")
    return model, gunluk


def b_bolumu():
    from transformers import AutoTokenizer
    import peft, transformers, trl
    baslik("B0. Ortam")
    print(f"transformers {transformers.__version__}, trl {trl.__version__}, peft {peft.__version__}")
    tok = AutoTokenizer.from_pretrained(AD)
    tok.padding_side = "right"
    print(f"eos {tok.eos_token!r}, pad {tok.pad_token!r}")
    egit, test = veri_hazirla(tok)
    egit_t = [tokenle(tok, e) for e in egit]
    test_t = [tokenle(tok, e) for e in test]
    lp_i = [len(k["prompt_ids"]) for k in egit_t]
    print(f"istem uzunluğu (şablonlu) ort. {np.mean(lp_i):.1f}, en çok {max(lp_i)} token; "
          f"en uzun dizi {max(len(k['prompt_ids']) + max(len(k['chosen_ids']), len(k['rejected_ids'])) for k in egit_t)} token")
    torch.cuda.reset_peak_memory_stats()

    baslik("B2. Referans log olasılıklarını önceden hesapla (adaptör kapalı, bir kez)")
    model0 = model_yukle()
    t0 = time.time()
    ref_e = ref_logp_hesapla(model0, tok, egit_t)
    ref_t = ref_logp_hesapla(model0, tok, test_t)
    print(f"{len(egit_t)} + {len(test_t)} çift için {time.time() - t0:.0f} sn")
    lw = np.array([len(k["chosen_ids"]) for k in test_t]); lr_ = np.array([len(k["rejected_ids"]) for k in test_t])
    print(f"sınama kümesi, referans altında: ln pi_ref(yw|x) ort. {ref_t[0].mean():.2f}, ln pi_ref(yl|x) ort. {ref_t[1].mean():.2f}; "
          f"token başına {np.mean(ref_t[0].numpy() / lw):.3f} ve {np.mean(ref_t[1].numpy() / lr_):.3f}")
    # istem maskesi: marj değişmez, örtük ödüller değişir
    b = batch_kur(tok, test_t[:8])
    with torch.no_grad():
        model0.eval()
        with model0.disable_adapter():
            a = dizi_logp(model0, b, istem_dahil=False)
            d = dizi_logp(model0, b, istem_dahil=True)
    n = a.numel() // 2
    print(f"istem maskesi: yanıt logp ort. {a[:n].mean():.2f}; istem dahil {d[:n].mean():.2f}; "
          f"(seçilen - reddedilen) farkı maskeli {(a[:n] - a[n:]).mean():.4f}, istem dahil {(d[:n] - d[n:]).mean():.4f}")
    del model0
    torch.cuda.empty_cache()

    baslik("B3. Taban modelin üretim uzunluğu (16 sınama istemi, açgözlü, en çok 128 token)")
    model = model_yukle()
    istemler = [e["istem"] for e in test[:16]]
    taban = uret_uzunluk(model, tok, istemler, adaptor_acik=False)
    print(f"taban: ort. uzunluk {np.mean([x[0] for x in taban]):.1f} token, 128'e çarpan {sum(1 for x in taban if not x[1])}/16")
    del model
    torch.cuda.empty_cache()

    baslik(f"B4. DPO eğitimi: LoRA r=16, lr {LR}, etkin batch {MIKRO * BIRIKIM}, {ADIM} adım (1 epoch), 2 beta değeri")
    kosular = {}
    sonuc_uz = {}
    for beta in (0.1, 0.5):
        model, gun = egit_kos(tok, egit_t, test_t, ref_e, ref_t, beta, f"beta={beta}")
        kosular[beta] = gun
        son = uret_uzunluk(model, tok, istemler, adaptor_acik=True)
        sonuc_uz[beta] = son
        print(f"  [beta={beta}] DPO sonrası: ort. uzunluk {np.mean([x[0] for x in son]):.1f} token, 128'e çarpan {sum(1 for x in son if not x[1])}/16")
        if beta == 0.1:
            torch.save({n_: p.detach().cpu() for n_, p in model.named_parameters() if "lora_" in n_}, GECICI / "adaptor_beta0.1.pt")
        del model
        torch.cuda.empty_cache()
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    baslik(f"B5. Özet tablo (sınama kümesi, {len(test_t)} çift)")
    print(f"{'beta':>6} {'başlangıç doğr.':>16} {'son doğruluk':>13} {'son marj':>9} {'ln pi/pi_ref (yw)':>18} {'(yl)':>8} {'doğr. seçilen uzun':>19} {'doğr. seçilen kısa':>19} {'üretim uzunluğu':>16}")
    for beta, gun in kosular.items():
        o0, o1 = gun[0][1], gun[-1][1]
        ul = np.mean([x[0] for x in sonuc_uz[beta]])
        print(f"{beta:>6} {o0['dogruluk']:>16.3f} {o1['dogruluk']:>13.3f} {o1['marj']:>9.3f} {o1['dw']:>18.2f} {o1['dl']:>8.2f} "
              f"{o1['dog_uzun']:>14.3f} (n={o1['n_uzun']}) {o1['dog_kisa']:>9.3f} (n={o1['n_kisa']}) {ul:>10.1f} (taban {np.mean([x[0] for x in taban]):.1f})")
    ornek_i = 3
    print("\nÖrnek istem:", test[ornek_i]["istem"][:150].replace("\n", " "))
    print("taban yanıt :", taban[ornek_i][2][:220].replace("\n", " "))
    print("DPO (0.1)   :", sonuc_uz[0.1][ornek_i][2][:220].replace("\n", " "))

    # --- şekil
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for beta, ren in zip((0.1, 0.5), ("#1f5fbf", "#c2571a")):
        gun = kosular[beta]
        st = [g_[0] for g_ in gun]
        ax[0].plot(st, [g_[1]["dogruluk"] for g_ in gun], "o-", color=ren, label=f"beta = {beta}")
        ax[0].plot(st, [g_[4]["dogruluk"] for g_ in gun], "^:", color=ren, alpha=0.6, label=f"beta = {beta} (ilk 100 eğitim çifti)")
        ax[1].plot(st, [g_[1]["marj"] for g_ in gun], "o-", color=ren, label=f"beta = {beta}")
        ax[2].plot(st, [g_[1]["dw"] for g_ in gun], "o-", color=ren, label=f"yw, beta = {beta}")
        ax[2].plot(st, [g_[1]["dl"] for g_ in gun], "s--", color=ren, alpha=0.6, label=f"yl, beta = {beta}")
    ax[0].axhline(0.5, color="gray", lw=0.6); ax[0].set_title("sınama: örtük ödül doğruluğu"); ax[0].set_xlabel("adım")
    ax[1].axhline(0, color="gray", lw=0.6); ax[1].set_title("sınama: ortalama marj r_hat_w - r_hat_l"); ax[1].set_xlabel("adım")
    ax[2].axhline(0, color="gray", lw=0.6); ax[2].set_title("sınama: ln pi/pi_ref (dizi toplamı)"); ax[2].set_xlabel("adım")
    ax[0].legend(fontsize=8); ax[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(CIKTI / "0022_dpo_egrileri.png", dpi=130)
    plt.close(fig)



# ================================================================ C. TRL karşılaştırması
def c_bolumu():
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer
    baslik("C1. TRL DPOTrainer ile aynı batch'te sayısal karşılaştırma (beta = 0.1, eğitilmiş adaptör)")
    tok = AutoTokenizer.from_pretrained(AD)
    tok.padding_side = "right"
    ham = __import__("datasets").load_dataset("trl-lib/ultrafeedback_binarized", split="train")
    n = 8
    test = None
    # B ile aynı sınama verisi: aynı süzgeç, aynı aralık
    test = veri_sec(tok, ham.select(range(20000, 40000)), N_TEST)
    test_t = [tokenle(tok, e) for e in test]
    ds = Dataset.from_list([dict(prompt=tok.apply_chat_template([{"role": "user", "content": e["istem"]}], tokenize=False, add_generation_prompt=True),
                                 chosen=e["secilen"], rejected=e["reddedilen"]) for e in test[:n]])
    # TRL'ye taban model + peft_config verilir: referans = adaptör kapalı taban model.
    # (Eğitilmiş bir PeftModel verilirse TRL onu "önceden eğitilmiş adaptör" sayar ve referans olarak kopyasını kullanır; kayıp ln 2 çıkar.)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    taban = AutoModelForCausalLM.from_pretrained(AD, dtype=torch.bfloat16).to("cuda")
    args = DPOConfig(output_dir=str(GECICI), beta=0.1, per_device_train_batch_size=n, bf16=True, report_to=[],
                     max_length=None, precompute_ref_log_probs=False, save_strategy="no", logging_strategy="no", seed=SEED)
    trainer = DPOTrainer(model=taban, args=args, train_dataset=ds, processing_class=tok, peft_config=cfg)
    model = trainer.model
    dosya = GECICI / "adaptor_beta0.1.pt"
    if dosya.exists():
        durum = torch.load(dosya)
        kaynak = "B bölümünde eğitilen beta=0.1 adaptörü"
    else:
        g = torch.Generator().manual_seed(SEED)
        durum = {n_: (torch.randn(p.shape, generator=g) * 0.02) for n_, p in model.named_parameters() if "lora_" in n_}
        kaynak = "rastgele küçük adaptör (B çalışmadı)"
    with torch.no_grad():
        ad_ = dict(model.named_parameters())
        for k, v in durum.items():
            ad_[k].data.copy_(v.to(ad_[k].dtype).to(ad_[k].device))
    print(f"adaptör: {kaynak}; kopyalanan tensör {len(durum)}")
    tds = trainer.train_dataset
    ayni = all(tds[i]["prompt_ids"] == test_t[i]["prompt_ids"] and tds[i]["chosen_ids"] == test_t[i]["chosen_ids"]
               and tds[i]["rejected_ids"] == test_t[i]["rejected_ids"] for i in range(n))
    kontrol("TRL'nin token'ları (istem, seçilen, reddedilen) bizimkiyle aynı", ayni)
    b_trl = trainer.data_collator([tds[i] for i in range(n)])
    b_biz = batch_kur(tok, test_t[:n], aygit="cpu")
    kontrol("TRL'nin batch'i (input_ids, completion_mask) bizimkiyle aynı",
            bool((b_trl["input_ids"] == b_biz["input_ids"]).all() and (b_trl["completion_mask"] == b_biz["completion_mask"]).all()))
    b_trl = {k: v.to("cuda") for k, v in b_trl.items()}
    model.eval()
    with torch.no_grad():
        trl_kayip = trainer.compute_loss(model, dict(b_trl)).item()
        # kendi kaybımız: aynı batch, referans adaptör kapalı (disable_adapter)
        b = batch_kur(tok, test_t[:n])
        lp = dizi_logp(model, b)
        with model.disable_adapter():
            lr_ = dizi_logp(model, b)
        h = lp.numel() // 2
        biz, rw, rl = dpo_kaybi(lp[:h], lp[h:], lr_[:h], lr_[h:], 0.1)
        biz = biz.item()
        # önceden hesaplanmış referansla (B2'deki yol): referans ayrı çalıştırmada, bs=4
        ref_w, ref_l = ref_logp_hesapla(model, tok, test_t[:n])
        biz_onceden = dpo_kaybi(lp[:h], lp[h:], ref_w.to("cuda"), ref_l.to("cuda"), 0.1)[0].item()
    print(f"TRL kaybı                     : {trl_kayip:.6f}")
    print(f"kendi kaybımız (aynı batch)   : {biz:.6f}")
    print(f"kendi kaybımız (önceden ref.) : {biz_onceden:.6f}")
    print(f"mutlak fark (TRL - biz)       : {abs(trl_kayip - biz):.2e}; (biz - önceden ref.) {abs(biz - biz_onceden):.2e}")
    print(f"batch ödülleri: r_hat_w {rw.mean():+.4f}, r_hat_l {rl.mean():+.4f}, doğruluk {(rw > rl).float().mean():.3f}")
    kontrol("DPO kaybı TRL ile aynı (bf16 gürültüsü içinde, 5e-3)", abs(trl_kayip - biz) < 5e-3 and abs(trl_kayip - math.log(2)) > 1e-3)
    # IPO: TRL'nin biçimi (uzunluk normlu), kendi yazımımızla
    trainer.loss_types = ["ipo"]
    trainer.loss_weights = [1.0]
    with torch.no_grad():
        trl_ipo = trainer.compute_loss(model, dict(b_trl)).item()
        lw = torch.tensor([len(k["chosen_ids"]) for k in test_t[:n]], device="cuda").float()
        ll = torch.tensor([len(k["rejected_ids"]) for k in test_t[:n]], device="cuda").float()
        d = (lp[:h] - lr_[:h]) / lw - (lp[h:] - lr_[h:]) / ll
        biz_ipo = ((d - 1 / (2 * 0.1)) ** 2).mean().item()
    print(f"IPO (uzunluk normlu, tau = beta = 0.1): TRL {trl_ipo:.6f}, kendi yazımız {biz_ipo:.6f}, fark {abs(trl_ipo - biz_ipo):.2e}")
    kontrol("IPO kaybı TRL ile aynı (5e-3 göreli)", abs(trl_ipo - biz_ipo) < 5e-3 * max(1.0, abs(biz_ipo)))


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, torch {torch.__version__}"
          + (f", aygıt {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() and "A" != TUR else ""))
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    GECICI.mkdir(exist_ok=True)
    if "A" in TUR:
        a_bolumu()
    if "B" in TUR:
        b_bolumu()
    if "C" in TUR:
        c_bolumu()
