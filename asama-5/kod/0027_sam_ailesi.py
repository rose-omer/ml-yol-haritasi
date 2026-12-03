"""Ders 0027 — SAM, SAM 2 ve SAM 3.

Bölümler:
  1. Modeller: SAM ViT-B ve SAM 2.1 Hiera-T parametre dağılımı (kodlayıcı / istem kodlayıcı / çözücü / bellek)
  2. İstem kodlayıcı: rastgele Fourier konum kodlaması sıfırdan (elle örnek + gerçek modelle fark)
  3. Belirsizlik: tek nokta, üç maske ve IoU tahmini (COCO val2017, 100 görüntü); en küçük kayıp kuralı elle + gradyan
  4. Amortize hız: görüntü kodlayıcı bir kez, istem + çözücü istem başına
  5. SAM 2: vtest.avi'de nokta istemiyle maske yayma; SAM görüntü modu + Lucas-Kanade noktalarına karşı kare başına IoU;
     bellek bankası boyutları (kanca ile ölçülür), örtülme başlığı, kare başına milisaniye
  6. SAM 3: HF `facebook/sam3` kapılı (erişim onayı) olduğundan BU MAKİNEDE ÇALIŞTIRILMADI. Eşdeğer: Grounding DINO (metin) +
     SAM 2 (kutu istemi) boru hattı; SAM 3'ün ölçütleri (pmF1, IL_MCC, cgF1) bu boru hattına uygulanır; varlık başlığı elle örnek

Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0027_sam_ailesi.py > asama-5/kod/cikti/0027_cikti.txt
Tohum sabit.
"""
import gc
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK / "veri" / "coco"
VIDEO = KOK.parent / "asama-4" / "veri" / "opencv" / "vtest.avi"
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 0
SAM1 = "facebook/sam-vit-base"
SAM2 = "facebook/sam2.1-hiera-tiny"
GD = "IDEA-Research/grounding-dino-tiny"
import os
N_GOR = int(os.environ.get('N27_GOR', 100))        # Bölüm 3: görüntü sayısı
N_KARE = int(os.environ.get('N27_KARE', 150))       # Bölüm 5: video karesi
NOKTALAR = [(268, 226), (266, 250), (262, 288)]  # vtest.avi 0. kare: soldaki yaya; baş, gövde, bacak (x, y)
# Elle işaretlenmiş çokgenler (vtest.avi, soldaki yaya; 6x büyütülmüş, 10 pikselde ızgaralı kırpımlardan okundu; hata ~ ±2 piksel).
# Örtülü karelerde (kapı işareti ve direk) yalnız görünen parçalar işaretlenmiştir; her kare birden çok çokgen olabilir.
EL_MASKE = {
    0: [[(263, 221), (271, 221), (273, 226), (272, 232), (276, 236), (278, 246), (279, 258), (279, 270), (281, 276), (281, 290), (280, 305),
         (274, 307), (272, 298), (270, 290), (266, 300), (267, 307), (259, 308), (258, 296), (259, 280), (255, 272), (254, 258), (255, 244),
         (258, 236), (263, 233), (262, 226)]],
    25: [[(384, 189), (391, 189), (393, 196), (392, 201), (397, 207), (398, 220), (397, 233), (395, 245), (394, 258), (394, 268), (389, 271),
          (385, 270), (384, 258), (382, 245), (378, 236), (374, 230), (373, 215), (376, 206), (382, 201), (383, 194)]],
    50: [[(413, 181), (421, 181), (423, 188), (424, 193), (424, 202), (412, 202), (410, 198), (410, 192), (412, 187)],
         [(410, 203), (413, 203), (413, 243), (410, 243)],
         [(413, 243), (424, 243), (425, 255), (424, 260), (420, 262), (413, 262), (412, 255)]],
    75: [[(418, 183), (424.5, 183), (424.5, 203), (411, 203), (410, 198), (413, 195), (417, 193), (416, 187)],
         [(399, 214), (405, 210), (411, 206), (412, 214), (406, 220), (399, 220)],
         [(410.5, 203), (413, 203), (413, 244), (410.5, 244)],
         [(411, 244), (424.5, 244), (424.5, 258), (421, 263), (411, 263), (409, 255)]],
    100: [[(431, 181), (437, 181), (439, 188), (447, 191), (449, 203), (431, 203), (431, 190)],
          [(445, 203), (450.5, 203), (451, 221), (446, 221)],
          [(432, 244), (447, 244), (448, 252), (446, 258), (438, 258), (434, 257), (432, 250)]],
    149: [[(440, 195), (447, 195), (450, 201), (458, 210), (459, 230), (457, 243), (444, 243), (444, 210), (441, 203)],
          [(444, 243), (456, 243), (456, 262), (454, 274), (447, 276), (444, 272), (444, 255)],
          [(433, 244), (442, 244), (442, 258), (440, 266), (435, 266), (433, 258)]],
}
N_GD = int(os.environ.get('N27_GD', 300))         # Bölüm 6: görüntü sayısı
torch.set_grad_enabled(False)
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bolum(ad):
    print(f"\n=== {ad} ===", flush=True)


def esle(ad, f, n=20, isin=3):
    """f() çağrısının milisaniyesi (ortalama, GPU eşzamanlı)."""
    for _ in range(isin):
        f()
    sync()
    t = time.perf_counter()
    for _ in range(n):
        f()
    sync()
    return (time.perf_counter() - t) / n * 1000


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def nparam(m):
    return sum(p.numel() for p in m.parameters())


def merkez_nokta(maske):
    """Maskenin sınırına en uzak iç piksel (x, y)."""
    d = distance_transform_edt(np.pad(maske, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(d.argmax(), d.shape)
    return int(x), int(y)


# ---------------------------------------------------------------------------------------------
# Bölüm 2: rastgele Fourier konum kodlaması (SAM Ek A: istem kodlayıcı; Tancik ve ark. 2020 tarzı)
# ---------------------------------------------------------------------------------------------
def konum_kodla(xy, G, boy):
    """xy (..., 2) piksel (x, y); G (2, F) Gauss matrisi; boy: kare kenarı. Dönen (..., 2F): [sin, cos]."""
    c = 2 * (xy + 0.5) / boy - 1          # piksel merkezi, [-1, 1]
    a = 2 * np.pi * (c @ G)
    return torch.cat([a.sin(), a.cos()], -1)


def sifir_basi_kayip(z, g, gama=2.0):
    """SAM Ek A kaybı: 20 · odak + 1 · dice. z (M, P) logit, g (P,) hedef. Dönen: (M,) kayıp, odak, dice."""
    p = z.sigmoid()
    pt = p * g + (1 - p) * (1 - g)
    odak = (-((1 - pt) ** gama) * pt.clamp_min(1e-12).log()).mean(1)
    dice = 1 - (2 * (p * g).sum(1) + 1) / (p.sum(1) + g.sum() + 1)
    return 20 * odak + dice, odak, dice


def bolum1_2(m1, v2):
    bolum("1. Modeller: parametre dağılımı")
    toplam1 = nparam(m1)
    print(f"SAM ViT-B ({SAM1}): görüntü kodlayıcı {nparam(m1.vision_encoder):,}; istem kodlayıcı {nparam(m1.prompt_encoder):,}; "
          f"maske çözücü {nparam(m1.mask_decoder):,}; toplam {toplam1:,}")
    print(f"  çözücü + istem payı: {(nparam(m1.prompt_encoder) + nparam(m1.mask_decoder)) / toplam1:.4f}; "
          f"kodlayıcı payı: {nparam(m1.vision_encoder) / toplam1:.4f}")
    toplam2 = nparam(v2)
    ad = {n: nparam(c) for n, c in v2.named_children()}
    print(f"SAM 2.1 Hiera-T ({SAM2}): görüntü kodlayıcı {ad['vision_encoder']:,}; istem kodlayıcı {ad['prompt_encoder']:,}; "
          f"maske çözücü {ad['mask_decoder']:,}; bellek dikkati {ad['memory_attention']:,}; bellek kodlayıcı {ad['memory_encoder']:,}; "
          f"nesne işaretçisi izdüşümü {ad['object_pointer_proj']:,}; toplam {toplam2:,}")
    print(f"  bellek bileşenleri (dikkat + kodlayıcı + işaretçi): {(ad['memory_attention'] + ad['memory_encoder'] + ad['object_pointer_proj']) / toplam2:.4f} pay")
    cfg = v2.config
    print(f"  bellek yapılandırması: num_maskmem {cfg.num_maskmem}, bellek dikkati katman {cfg.memory_attention_num_layers}, "
          f"en çok işaretçi {cfg.max_object_pointers_in_encoder}, bellek kanalı {cfg.memory_encoder_output_channels}")

    bolum("2. İstem kodlayıcı: rastgele Fourier konum kodlaması")
    pe = m1.prompt_encoder
    G = pe.shared_embedding.positional_embedding.float().cpu()
    sg = float(G.std())
    print(f"Gauss matrisi G: {tuple(G.shape)}; std {sg:.3f}; gömme boyu 2·{G.shape[1]} = {2 * G.shape[1]}")
    # (a) elle örnek: G (2,2), nokta (x, y) = (0.75, 0.25) normalleştirilmiş, boy 1.0
    Gk = torch.tensor([[1.0, 0.0], [0.5, 2.0]])
    xy = torch.tensor([0.75, 0.25])
    c = 2 * xy - 1
    a = 2 * np.pi * (c @ Gk)
    print(f"elle örnek: c = 2·xy-1 = {c.tolist()}; c@G = {(c @ Gk).tolist()}; 2π·c@G = {[round(v, 4) for v in a.tolist()]}")
    k = torch.cat([a.sin(), a.cos()])
    print(f"  [sin, cos] = {[round(v, 4) for v in k.tolist()]}  (beklenen yaklaşık [1, 0, 0, 1])")
    # (b) gerçek model: bir ön plan noktası + dolgu noktası
    pt = torch.tensor([[[[300.0, 420.0]]]], device=CIHAZ)    # 1024 girdi uzayında (x, y)
    lab = torch.tensor([[[1]]], device=CIHAZ)
    sp, dn = pe(input_points=pt, input_labels=lab, input_boxes=None, input_masks=None)
    benim = konum_kodla(torch.tensor([300.0, 420.0]), G, 1024) + pe.point_embed[1].weight[0].float().cpu()
    benim_dolgu = pe.not_a_point_embed.weight[0].float().cpu()
    print(f"nokta (300, 420) 1024 uzayında: sparse gömme {tuple(sp.shape)} (nokta + dolgu); yoğun gömme {tuple(dn.shape)}")
    print(f"  kendi konum_kodla + 'ön plan' gömmesi ile modelin nokta gömmesi: en büyük fark {(sp[0, 0, 0].cpu() - benim).abs().max():.2e}")
    print(f"  dolgu noktası = not_a_point gömmesi: en büyük fark {(sp[0, 0, 1].cpu() - benim_dolgu).abs().max():.2e}")
    # yakın noktaların gömme benzerliği: konum yakınsa kosinüs yüksek
    cs = lambda p, q: float(F.cosine_similarity(konum_kodla(torch.tensor(p), G, 1024), konum_kodla(torch.tensor(q), G, 1024), dim=0))
    yari = float(np.sqrt(np.log(2) / (2 * np.pi ** 2 * sg ** 2)) * 1024 / 2)
    print(f"  çekirdek yarı değeri (k = 0.5): ‖Δc‖ = sqrt(ln2 / (2π²σ²)) -> {yari:.1f} piksel (1024 uzayında)")
    for q in ([304., 420.], [340., 420.], [500., 420.], [900., 100.]):
        d = (torch.tensor(q) - torch.tensor([300., 420.])) * 2 / 1024
        kur = float(torch.exp(-2 * np.pi ** 2 * sg ** 2 * (d ** 2).sum()))
        print(f"  kosinüs benzerliği (300,420) ~ ({q[0]:.0f},{q[1]:.0f}): ölçülen {cs([300., 420.], q):.4f}; çekirdek exp(-2π²σ²‖Δc‖²) = {kur:.4f}")
    # yoğun istem (maske): evrişim ile 256x64x64
    mk = torch.zeros(1, 1, 256, 256, device=CIHAZ)
    print(f"maske istemi 256x256 -> yoğun gömme {tuple(pe.mask_embed(mk).shape)} (iki 2x2 adım-2 evrişim: 4x küçülme, 1x1: kanal 256)")
    # kutu: iki köşe, "sol-üst" ve "sağ-alt" gömmesi
    bx = torch.tensor([[[100.0, 150.0, 500.0, 700.0]]], device=CIHAZ)
    sb, _ = pe(input_points=None, input_labels=None, input_boxes=bx, input_masks=None)
    print(f"kutu istemi: sparse gömme {tuple(sb.shape)} (2 köşe jetonu)")

    bolum("2b. Eğitim kaybı: en küçük kayıp kuralı (elle örnek)")
    g = torch.tensor([1., 1., 0., 0.])
    z = torch.tensor([[2., 1., -1., -2.], [3., 3., 3., -3.], [0., 0., 0., 0.]])
    L, odak, dice = sifir_basi_kayip(z, g)
    iouler = []
    for i in range(3):
        p = z[i].sigmoid()
        pred = (z[i] > 0).float()
        j = float((pred * g).sum() / ((pred + g) > 0).sum())
        iouler.append(j)
        print(f"maske {i}: sigmoid {[round(v, 4) for v in p.tolist()]}; odak {odak[i]:.4f}; dice {dice[i]:.4f}; 20·odak + dice = {L[i]:.4f}; "
              f"eşiklenmiş IoU {j:.4f}")
    en = int(L.argmin())
    print(f"en küçük kayıp: maske {en}")
    zp = z.clone().requires_grad_(True)
    with torch.enable_grad():
        Lg, _, _ = sifir_basi_kayip(zp, g)
        Lg.min().backward()
    print(f"gradyan normu (maske başına): {[round(float(zp.grad[i].norm()), 4) for i in range(3)]}  (yalnız maske {en} sıfırdan farklı)")
    from torchvision.ops import sigmoid_focal_loss
    odak_tv = sigmoid_focal_loss(z, g.expand(3, -1), alpha=-1, gamma=2.0, reduction="none").mean(1)
    print(f"torchvision sigmoid_focal_loss (alpha=-1, gamma=2) ile odak kaybı farkı: {(odak_tv - odak).abs().max():.2e}")
    # IoU başlığı hedefi ve MSE
    ioh = torch.tensor([0.9, 0.5, 0.3])
    ioh_hedef = torch.tensor(iouler)
    print(f"IoU başlığı: tahmin {[round(v, 2) for v in ioh.tolist()]}, gerçek IoU {[round(v, 4) for v in ioh_hedef.tolist()]}; MSE = {((ioh - ioh_hedef) ** 2).mean():.4f}")


# ---------------------------------------------------------------------------------------------
# Bölüm 3-4: SAM görüntü modu
# ---------------------------------------------------------------------------------------------
def coco_secim(n):
    from pycocotools.coco import COCO
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(VERI / "annotations" / "instances_val2017.json"))
    ids = sorted(int(p.stem) for p in (VERI / "val2017").glob("*.jpg"))
    sec = []
    for i in ids:
        an = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] >= 4000]
        if not an:
            continue
        a = max(an, key=lambda t: t["area"])
        sec.append((i, a, coco.annToMask(a).astype(bool)))
        if len(sec) == n:
            break
    return coco, sec


def sam1_calistir(proc, m, im, noktalar, etiket=None, coklu=True, emb=None):
    """im PIL; noktalar [(x, y), ...] orijinal piksel. Dönen: (maskeler (3|1, H, W) bool, iou_tahmin (3|1,), emb)."""
    inp = proc(im, input_points=[[list(map(list, noktalar))]], input_labels=[[etiket or [1] * len(noktalar)]], return_tensors="pt").to(CIHAZ)
    if emb is None:
        emb = m.get_image_embeddings(inp["pixel_values"])
    o = m(image_embeddings=emb, input_points=inp["input_points"], input_labels=inp["input_labels"], multimask_output=coklu)
    mk = proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
    return mk.numpy().astype(bool), o.iou_scores[0, 0].cpu().numpy(), emb


def bolum3_4(m1, proc1):
    bolum("3. Belirsizlik: tek nokta, üç maske ve IoU tahmini (COCO val2017)")
    coco, sec = coco_secim(N_GOR)
    print(f"görüntü {len(sec)}; her görüntüde en büyük (alan >= 4000) örnek; istem: örnek maskesinin sınırına en uzak iç nokta")
    s3 = np.zeros((len(sec), 3))            # her maske için gerçek IoU
    tah = np.zeros((len(sec), 3))           # tahmin edilen IoU
    tek, cok3 = [], []
    alan = np.zeros((len(sec), 3))
    en_iyi = None
    for k, (iid, a, gt) in enumerate(sec):
        im = Image.open(VERI / "val2017" / f"{iid:012d}.jpg").convert("RGB")
        x, y = merkez_nokta(gt)
        mk, sk, emb = sam1_calistir(proc1, m1, im, [(x, y)])
        s3[k] = [iou(mk[j], gt) for j in range(3)]
        tah[k] = sk
        alan[k] = [mk[j].sum() / gt.sum() for j in range(3)]
        mt, _, _ = sam1_calistir(proc1, m1, im, [(x, y)], coklu=False, emb=emb)
        tek.append(iou(mt[0], gt))
        # 3 nokta: merkez + 2 rastgele iç nokta -> tek maske
        iy, ix = np.nonzero(gt)
        sec_ix = rng.choice(len(ix), 2, replace=False)
        pts = [(x, y)] + [(int(ix[i]), int(iy[i])) for i in sec_ix]
        m3, _, _ = sam1_calistir(proc1, m1, im, pts, coklu=False, emb=emb)
        cok3.append(iou(m3[0], gt))
        yay = s3[k].max() - s3[k].min()
        if en_iyi is None or yay > en_iyi[0]:
            en_iyi = (yay, k, iid, (x, y), mk.copy(), sk.copy(), gt)
    sec_t = tah.argmax(1)
    n = len(sec)
    print(f"ortalama gerçek IoU (COCO örneğiyle): maske 0 {s3[:, 0].mean():.4f}; maske 1 {s3[:, 1].mean():.4f}; maske 2 {s3[:, 2].mean():.4f}")
    print(f"üç maskenin en iyisi (kâhin): {s3.max(1).mean():.4f}; en yüksek IoU tahminli maske: {s3[np.arange(n), sec_t].mean():.4f}; "
          f"tek çıktı kipi (multimask_output=False): {np.mean(tek):.4f}; 3 nokta + tek çıktı: {np.mean(cok3):.4f}")
    print(f"maske alanı / örnek alanı, ortanca: maske 0 {np.median(alan[:, 0]):.3f}; maske 1 {np.median(alan[:, 1]):.3f}; maske 2 {np.median(alan[:, 2]):.3f}; "
          f"alan sırası maske 0 >= 1 >= 2 olan görüntü {int(((alan[:, 0] >= alan[:, 1]) & (alan[:, 1] >= alan[:, 2])).sum())} / {n}")
    eslesen = s3 >= 0.5
    print(f"örnekle IoU >= 0.5 olan maske: {int(eslesen.sum())} / {3 * n}; bunlarda IoU tahmini ile gerçek IoU: ortalama |fark| {np.abs(tah - s3)[eslesen].mean():.4f}, "
          f"Pearson r {np.corrcoef(tah[eslesen], s3[eslesen])[0, 1]:.4f}")
    print(f"örnekle IoU < 0.5 olan maskelerde (başka bir bütün/parça) ortalama IoU tahmini: {tah[~eslesen].mean():.4f}  (tahmin, maskenin kapsadığı nesneye göredir; COCO etiketine göre değil)")
    print(f"en yüksek tahminli maske COCO örneğiyle örtüşmüyor (IoU < 0.5) olan görüntü: {int((s3[np.arange(n), sec_t] < 0.5).sum())} / {n}; kâhin en iyisi < 0.5: {int((s3.max(1) < 0.5).sum())} / {n}")
    print(f"tahminle seçilen maske dağılımı (0/1/2): {[int((sec_t == j).sum()) for j in range(3)]}; kâhin seçimi (0/1/2): {[int((s3.argmax(1) == j).sum()) for j in range(3)]}")
    yay = s3.max(1) - s3.min(1)
    print(f"üç maske arası IoU yayılımı (max - min): ortalama {yay.mean():.4f}; > 0.2 olan görüntü {int((yay > 0.2).sum())} / {n}")

    # Şekil: belirsizlik
    _, k, iid, (x, y), mk, sk, gt = en_iyi
    im = np.array(Image.open(VERI / "val2017" / f"{iid:012d}.jpg").convert("RGB"))
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    ax[0].imshow(im); ax[0].imshow(gt, alpha=0.45, cmap="Greens"); ax[0].plot([x], [y], "r*", ms=14)
    ax[0].set_title("gerçek örnek + nokta istemi", fontsize=10)
    for j in range(3):
        ax[j + 1].imshow(im); ax[j + 1].imshow(mk[j], alpha=0.5, cmap="Blues")
        ax[j + 1].plot([x], [y], "r*", ms=14)
        ax[j + 1].set_title(f"maske {j}: tahmin {sk[j]:.2f}, gerçek IoU {iou(mk[j], gt):.2f}", fontsize=10)
    for a_ in ax:
        a_.axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0027_belirsizlik.png", dpi=110); plt.close()
    print(f"şekil: 0027_belirsizlik.png (görüntü {iid}, yayılım {en_iyi[0]:.3f})")

    bolum("4. Amortize hız: görüntü kodlayıcı bir kez; istem + çözücü istem başına")
    iid, a, gt = sec[0]
    im = Image.open(VERI / "val2017" / f"{iid:012d}.jpg").convert("RGB")
    inp = proc1(im, input_points=[[[list(merkez_nokta(gt))]]], input_labels=[[[1]]], return_tensors="pt").to(CIHAZ)
    emb0 = m1.get_image_embeddings(inp["pixel_values"])
    o3 = m1(image_embeddings=emb0, input_points=inp["input_points"], input_labels=inp["input_labels"], multimask_output=True)
    o1 = m1(image_embeddings=emb0, input_points=inp["input_points"], input_labels=inp["input_labels"], multimask_output=False)
    print(f"görüntü gömmesi {tuple(emb0.shape)}; multimask_output=True: maskeler {tuple(o3.pred_masks.shape)}, iou_scores {tuple(o3.iou_scores.shape)}; "
          f"multimask_output=False: maskeler {tuple(o1.pred_masks.shape)}, iou_scores {tuple(o1.iou_scores.shape)}")
    t_kod = esle("kodlayıcı", lambda: m1.get_image_embeddings(inp["pixel_values"]), n=20)
    emb = m1.get_image_embeddings(inp["pixel_values"])
    sonuc = {}
    for K in (1, 8, 32, 64):
        pts = inp["input_points"].repeat(1, K, 1, 1)
        lab = inp["input_labels"].repeat(1, K, 1)
        sonuc[K] = esle("cozucu", lambda: m1(image_embeddings=emb, input_points=pts, input_labels=lab, multimask_output=True), n=20)
    print(f"görüntü kodlayıcı (1024x1024, ViT-B, fp32): {t_kod:.1f} ms / görüntü")
    for K, t in sonuc.items():
        print(f"istem kodlayıcı + maske çözücü, {K:>3} istem birlikte: {t:.2f} ms toplam; istem başına {t / K:.3f} ms")
    K = 64
    print(f"{K} nesne: kodlayıcı bir kez + çözücü = {t_kod + sonuc[K]:.1f} ms; her istem için kodlayıcıyı yeniden çalıştırsaydık {K * (t_kod + sonuc[1]):.0f} ms "
          f"(amortizasyon kazancı {K * (t_kod + sonuc[1]) / (t_kod + sonuc[K]):.1f}x)")
    return sec


# ---------------------------------------------------------------------------------------------
# Bölüm 5: SAM 2 video
# ---------------------------------------------------------------------------------------------
def el_maske(cokgenler, H, W):
    m = np.zeros((H, W), np.uint8)
    for c in cokgenler:
        cv2.fillPoly(m, [np.round(np.array(c)).astype(np.int32)], 1)
    return m.astype(bool)


def kareleri_oku(n):
    c = cv2.VideoCapture(str(VIDEO))
    fr = []
    for _ in range(n):
        ok, f = c.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return fr


def sam2_izle(m2, p2, fr, noktalar):
    """0. kareye ön plan noktaları ver, bütün videoya yay. Dönen: maskeler {t: (H,W) bool}, nesne-var logiti {t}, kare başına ms listesi."""
    H, W = fr[0].shape[:2]
    s = p2.init_video_session(video=fr, inference_device=CIHAZ, dtype=torch.float32)
    p2.add_inputs_to_inference_session(inference_session=s, frame_idx=0, obj_ids=1, input_points=[[list(map(list, noktalar))]],
                                       input_labels=[[[1] * len(noktalar)]])
    m2(inference_session=s, frame_idx=0)
    maske, skor, sure = {}, {}, []
    it = m2.propagate_in_video_iterator(s)
    while True:
        sync(); t = time.perf_counter()
        try:
            oo = next(it)
        except StopIteration:
            break
        sync(); sure.append((time.perf_counter() - t) * 1000)
        mk = F.interpolate(oo.pred_masks[:, :1].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0
        maske[oo.frame_idx] = mk.cpu().numpy()
        skor[oo.frame_idx] = float(oo.object_score_logits.flatten()[0])
    return maske, skor, sure


def bolum5(m1, proc1):
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    bolum("5. SAM 2: videoda nokta istemiyle maske yayma (vtest.avi)")
    fr = kareleri_oku(N_KARE)
    H, W = fr[0].shape[:2]
    print(f"video: {VIDEO.name}, {len(fr)} kare, {W}x{H}; istem: 0. kare, {len(NOKTALAR)} ön plan noktası {NOKTALAR} (elle seçildi: soldaki yaya; baş, gövde, bacak)")
    m2 = Sam2VideoModel.from_pretrained(SAM2).to(CIHAZ).eval()
    p2 = Sam2VideoProcessor.from_pretrained(SAM2)
    # kancalar: görüntü kodlayıcı süresi ve bellek dikkatinin anahtar sayısı
    zaman = {"kod": 0.0, "n": 0}
    bellek = []
    t0 = {}

    def ph(mod, a):
        sync(); t0["t"] = time.perf_counter()

    def poh(mod, a, o):
        sync(); zaman["kod"] += time.perf_counter() - t0["t"]; zaman["n"] += 1

    def mh(mod, a, kw, o):
        bellek.append((kw["memory"].shape[0], kw["num_object_pointer_tokens"], kw["current_vision_features"].shape[0]))

    h1 = m2.vision_encoder.register_forward_pre_hook(ph)
    h2 = m2.vision_encoder.register_forward_hook(poh)
    h3 = m2.memory_attention.register_forward_hook(mh, with_kwargs=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    maskeler2, skor2, sure = sam2_izle(m2, p2, fr, NOKTALAR)
    print(f"yayılan kare {len(maskeler2)}; tepe GPU belleği {(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 1e9:.2f} GB")
    ms = np.array(sure[3:])
    print(f"kare başına süre (kodlayıcı + bellek dikkati + çözücü + bellek kodlayıcı, ilk 3 kare hariç): ortalama {ms.mean():.1f} ms, ortanca {np.median(ms):.1f} ms "
          f"({1000 / ms.mean():.1f} kare/sn); yalnız görüntü kodlayıcı: {zaman['kod'] / max(zaman['n'], 1) * 1000:.1f} ms / çağrı")
    # bellek bankası boyutları
    son = bellek[-1]
    print(f"bellek dikkati çağrısı {len(bellek)}; sorgu belirteci (kare) {son[2]}; bellek belirteci: ilk çağrı {bellek[0][0]} (işaretçi belirteci {bellek[0][1]}), "
          f"{len(set(b[0] for b in bellek))} farklı bellek boyu, en çok {max(b[0] for b in bellek)} (işaretçi belirteci {max(b[1] for b in bellek)})")
    kmax = max(b[0] for b in bellek)
    d = m2.config.memory_attention_hidden_size
    mac = 4096 * kmax * d * 2 * m2.config.memory_attention_num_layers
    print(f"çapraz dikkat (yalnız QK^T ve AV) en çok: 4096 x {kmax} x {d} x 2 x {m2.config.memory_attention_num_layers} katman = {mac / 1e9:.1f} GMAC "
          f"({2 * mac / 1e12:.2f} TFLOP)")
    mb = 4096 * 64 * 4
    print(f"bir bellek karesi: 4096 belirteç x 64 kanal x 4 bayt = {mb / 2 ** 20:.2f} MiB (+ konum kodlaması aynı boyda)")
    h1.remove(); h2.remove(); h3.remove()

    # Referans: elle işaretlenmiş çokgenler
    el = {t: el_maske(pol, H, W) for t, pol in EL_MASKE.items() if t < len(fr)}
    mk0, _, _ = sam1_calistir(proc1, m1, Image.fromarray(fr[0]), NOKTALAR, coklu=False)
    print(f"0. kare: SAM 2 ile SAM 1 (aynı {len(NOKTALAR)} nokta, tek çıktı kipi) maske IoU = {iou(maskeler2[0], mk0[0]):.4f}")
    print(f"elle işaretlenmiş kare: {sorted(el)} (çokgen sayısı {[len(EL_MASKE[t]) for t in sorted(el)]}; alan {[int(el[t].sum()) for t in sorted(el)]} piksel)")
    iouk = {t: iou(maskeler2[t], el[t]) for t in sorted(el)}
    taban = {t: iou(maskeler2[0], el[t]) for t in sorted(el)}
    for t in sorted(el):
        print(f"  kare {t:>3}: SAM 2 alanı {int(maskeler2[t].sum()):>5}; elle alan {int(el[t].sum()):>5}; IoU {iouk[t]:.4f}; "
              f"hassasiyet {float((maskeler2[t] & el[t]).sum() / max(maskeler2[t].sum(), 1)):.4f}; duyarlık {float((maskeler2[t] & el[t]).sum() / el[t].sum()):.4f}; "
              f"0. kare maskesini sabit tutarsak IoU {taban[t]:.4f}")
    print(f"elle maskelere karşı ortalama IoU: SAM 2 {np.mean(list(iouk.values())):.4f}; sabit maske taban çizgisi {np.mean(list(taban.values())):.4f}")
    # zamansal kararlılık (elle işaret gerektirmez)
    ard = np.array([iou(maskeler2[t], maskeler2[t + 1]) for t in range(len(fr) - 1)])
    merkez = np.array([np.argwhere(maskeler2[t]).mean(0)[::-1] if maskeler2[t].any() else [np.nan, np.nan] for t in range(len(fr))])
    adim = np.linalg.norm(np.diff(merkez, axis=0), axis=1)
    alan = np.array([maskeler2[t].sum() for t in range(len(fr))])
    print(f"ardışık kare maske IoU: ortalama {ard.mean():.4f}; en küçük {ard.min():.4f} (kare {ard.argmin()} -> {ard.argmin() + 1})")
    print(f"maske merkezi adımı (piksel/kare): ortalama {np.nanmean(adim):.2f}; en büyük {np.nanmax(adim):.2f} (kare {int(np.nanargmax(adim))} -> {int(np.nanargmax(adim)) + 1})")
    print(f"SAM 2 maske alanı (piksel): ilk {alan[0]}, ortanca {int(np.median(alan))}, en küçük {alan.min()} (kare {alan.argmin()}), en büyük {alan.max()} (kare {alan.argmax()})")
    sk = np.array([skor2[t] for t in range(len(fr))])
    print(f"nesne-var logiti (object_score_logits): ortalama {sk.mean():.2f}; en küçük {sk.min():.2f} (kare {sk.argmin()}); negatif (nesne yok kararı) kare sayısı {int((sk < 0).sum())}")
    # video belirsizliği: yalnız gövde noktası
    m_tek, _, s_tek = sam2_izle(m2, p2, fr, [NOKTALAR[1]])
    i_tek = np.array([iou(m_tek[t], maskeler2[t]) for t in range(len(fr))])
    a_tek = np.array([m_tek[t].sum() for t in range(len(fr))])
    print(f"yalnız gövde noktası (1 nokta) ile SAM 2: 0. kare alanı {a_tek[0]} (3 nokta: {alan[0]}); 3 noktalı iziyle IoU: 0. kare {i_tek[0]:.4f}, kare ortalaması {i_tek.mean():.4f}, "
          f"en küçük {i_tek.min():.4f}; kare başına {np.mean(s_tek[3:]):.1f} ms")

    # Şekil: kareler + eğriler
    sec_k = [t for t in (0, 50, 100, 149) if t in el]
    fig = plt.figure(figsize=(15, 7.2))
    gs = fig.add_gridspec(2, 4)
    for j, t in enumerate(sec_k):
        a_ = fig.add_subplot(gs[0, j])
        ys, xs = np.nonzero(maskeler2[t])
        x0, x1 = max(int(xs.min()) - 60, 0), min(int(xs.max()) + 60, W)
        y0, y1 = max(int(ys.min()) - 40, 0), min(int(ys.max()) + 40, H)
        a_.imshow(fr[t][y0:y1, x0:x1]); a_.imshow(np.ma.masked_where(~maskeler2[t][y0:y1, x0:x1], maskeler2[t][y0:y1, x0:x1]), alpha=0.5, cmap="autumn")
        a_.contour(el[t][y0:y1, x0:x1], levels=[0.5], colors="cyan", linewidths=1.2)
        a_.set_title(f"kare {t}: IoU {iouk[t]:.2f} (kırmızı SAM 2, camgöbeği elle)", fontsize=9); a_.axis("off")
    ax2 = fig.add_subplot(gs[1, 0:2])
    ax2.plot(range(len(fr) - 1), ard, color="C3", label="SAM 2: ardışık kare maske IoU")
    ax2.plot(i_tek, color="C2", label="SAM 2 (1 nokta) / SAM 2 (3 nokta) IoU")
    ax2.plot(list(iouk), list(iouk.values()), "ko", label="SAM 2 / elle maske IoU")
    ax2.axhline(0.5, color="gray", ls=":", lw=1)
    ax2.set_xlabel("kare"); ax2.set_ylabel("IoU"); ax2.set_ylim(0, 1.02); ax2.legend(loc="lower left", fontsize=9)
    ax3 = fig.add_subplot(gs[1, 2:4])
    ax3.plot(sk, color="C0", label="nesne-var logiti"); ax3.axhline(0, color="gray", ls=":", lw=1)
    ax3.set_xlabel("kare"); ax3.set_ylabel("logit"); ax3.legend(loc="lower left", fontsize=9)
    plt.tight_layout(); plt.savefig(CIKTI / "0027_video.png", dpi=105); plt.close()
    print("şekil: 0027_video.png (kırmızı: SAM 2, camgöbeği çizgi: elle çokgen)")
    del m2, p2
    gc.collect(); (torch.cuda.empty_cache() if torch.cuda.is_available() else None)


# ---------------------------------------------------------------------------------------------
# Bölüm 6: SAM 3 eşdeğeri
# ---------------------------------------------------------------------------------------------
def mcc(tp, tn, fp, fn):
    d = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else 0.0


def bolum6():
    from pycocotools.coco import COCO
    import contextlib, io
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
    bolum("6. SAM 3: facebook/sam3 kapılı (erişim onayı gerekir; HTTP 401) — BU MAKİNEDE ÇALIŞTIRILMADI")
    print("eşdeğer boru hattı (SAM 3 DEĞİL): Grounding DINO tiny (metin -> kutu) + SAM 2.1 Hiera-T (kutu -> maske); "
          "SAM 3'ün PCS ölçütleri aynı boru hattına uygulanır")
    # elle örnek: varlık başlığı
    bolum("6a. Varlık başlığı: p(sorgu eşleşir) = p(kavram var) · p(sorgu eşleşir | kavram var) (SAM 3 §3)")
    sor = torch.tensor([0.90, 0.60, 0.20])
    for ad, pres, s in (("kavram var", 0.95, sor), ("kavram yok", 0.05, torch.tensor([0.70, 0.40, 0.30]))):
        son = pres * s
        print(f"{ad}: varlık {pres:.2f}; sorgu skorları {[round(float(v), 2) for v in s]}; çarpım {[round(v, 4) for v in son.tolist()]}; "
              f"eşik 0.5 ile kalan: {int((son >= 0.5).sum())}; varlık olmadan kalan: {int((s >= 0.5).sum())}")
    tp, tn, fp, fn = 40, 45, 5, 10
    pm = 0.8
    mc = mcc(tp, tn, fp, fn)
    print(f"cgF1 elle örnek: TP {tp}, TN {tn}, FP {fp}, FN {fn} -> IL_MCC = ({tp}·{tn} - {fp}·{fn}) / sqrt({tp + fp}·{tp + fn}·{tn + fp}·{tn + fn}) = {mc:.4f}; "
          f"pmF1 {pm}; cgF1 = 100 · {pm} · {mc:.4f} = {100 * pm * mc:.2f}")

    bolum("6b. Boru hattı: kavram = 'person', 'dog', 'bus' (COCO val2017 ilk %d görüntü)" % N_GD)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(VERI / "annotations" / "instances_val2017.json"))
    ids = sorted(int(p.stem) for p in (VERI / "val2017").glob("*.jpg"))[:N_GD]
    kat = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
    pg = AutoProcessor.from_pretrained(GD)
    mg = AutoModelForZeroShotObjectDetection.from_pretrained(GD).to(CIHAZ).eval()
    ps2 = Sam2Processor.from_pretrained(SAM2)
    ms2 = Sam2Model.from_pretrained(SAM2).to(CIHAZ).eval()
    ozel = set(pg.tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", "."]))
    esikler = [0.20, 0.30, 0.40, 0.50]
    t_gd, t_sam = [], []
    toplam = {}
    ornek = None
    for kavram in ("person", "dog", "bus"):
        cid = kat[kavram]
        # [esik] -> sayaçlar
        say = {e: dict(tp=0, tn=0, fp=0, fn=0, ptp=0, pfp=0, pfn=0) for e in esikler}
        for iid in ids:
            im = Image.open(VERI / "val2017" / f"{iid:012d}.jpg").convert("RGB")
            w, h = im.size
            gta = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, catIds=[cid], iscrowd=False))]
            var = len(gta) > 0
            inp = pg(images=im, text=f"{kavram} .", return_tensors="pt").to(CIHAZ)
            konum = [i for i, t in enumerate(inp["input_ids"][0].tolist()) if t not in ozel]
            sync(); t = time.perf_counter()
            o = mg(**inp)
            sync(); t_gd.append((time.perf_counter() - t) * 1000)
            sk = o.logits[0].sigmoid()[:, konum].max(1).values
            cx, cy, bw, bh = o.pred_boxes[0].unbind(-1)
            kutu = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1)
            gtm = [coco.annToMask(a).astype(bool) for a in gta]
            for e in esikler:
                kp = sk >= e
                kb, ks = kutu[kp], sk[kp]
                if len(kb):
                    iy = nms(kb, ks, 0.5)
                    kb, ks = kb[iy], ks[iy]
                bulundu = len(kb) > 0
                c = say[e]
                if var and bulundu: c["tp"] += 1
                elif var: c["fn"] += 1
                elif bulundu: c["fp"] += 1
                else: c["tn"] += 1
                # örnek düzeyi (yalnız olumlu görüntüler)
                if var:
                    maskeler = []
                    if bulundu:
                        kk = kb[:20].cpu().tolist()
                        si = ps2(images=im, input_boxes=[kk], return_tensors="pt").to(CIHAZ)
                        sync(); t = time.perf_counter()
                        os_ = ms2(**si, multimask_output=False)
                        sync()
                        if e == 0.30:
                            t_sam.append((time.perf_counter() - t) * 1000)
                        mm = ps2.post_process_masks(os_.pred_masks.cpu(), si["original_sizes"].cpu(), binarize=True)[0]
                        maskeler = [mm[j, 0].numpy().astype(bool) for j in range(mm.shape[0])]
                        if e == 0.30 and kavram == "person" and len(maskeler) >= 3 and (ornek is None or len(maskeler) > len(ornek[3])) and len(maskeler) <= 8:
                            ornek = (iid, kb[:20].cpu().numpy(), ks[:20].cpu().numpy(), maskeler)
                    if maskeler:
                        C = np.array([[1 - iou(pm_, g_) for g_ in gtm] for pm_ in maskeler])
                        r, cc = linear_sum_assignment(C)
                        eslesen = int(sum(C[i, j] <= 0.5 for i, j in zip(r, cc)))
                    else:
                        eslesen = 0
                    c["ptp"] += eslesen
                    c["pfp"] += len(maskeler) - eslesen
                    c["pfn"] += len(gtm) - eslesen
        toplam[kavram] = say
    for kavram, say in toplam.items():
        c0 = say[0.30]
        print(f"kavram '{kavram}': olumlu görüntü {c0['tp'] + c0['fn']}, olumsuz {c0['tn'] + c0['fp']}")
        for e in esikler:
            c = say[e]
            pm = 2 * c["ptp"] / max(2 * c["ptp"] + c["pfp"] + c["pfn"], 1)
            mc = mcc(c["tp"], c["tn"], c["fp"], c["fn"])
            print(f"  eşik {e:.2f}: TP {c['tp']:>3} FN {c['fn']:>3} FP {c['fp']:>3} TN {c['tn']:>3}; IL_MCC {mc:.4f}; pmF1 (maske IoU>=0.5) {pm:.4f}; cgF1 = {100 * pm * mc:.2f}")
    print(f"gecikme: Grounding DINO tiny {np.mean(t_gd):.1f} ms / görüntü; SAM 2 kutu istemi + maske çözücü (görüntü kodlayıcı dahil, <=20 kutu) {np.mean(t_sam):.1f} ms / görüntü")
    print("makale (SAM 3 §1): tek görüntü, 100+ nesne, H200 GPU: 30 ms (bu makinede doğrulanmadı)")

    # Şekil
    iid, kb, ks, mm = ornek
    kb, ks = kb[:len(mm)], ks[:len(mm)]
    im = np.array(Image.open(VERI / "val2017" / f"{iid:012d}.jpg").convert("RGB"))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    ax[0].imshow(im)
    for b, s in zip(kb, ks):
        ax[0].add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=2))
        ax[0].text(b[0], b[1], f"{s:.2f}", color="yellow", fontsize=8, va="bottom")
    ax[0].set_title("metin istemi 'person': kutular + skor", fontsize=10); ax[0].axis("off")
    ov = im.copy().astype(float)
    renk = plt.cm.tab10(np.arange(len(mm)) % 10)[:, :3] * 255
    for j, m_ in enumerate(mm):
        ov[m_] = 0.45 * ov[m_] + 0.55 * renk[j]
    ax[1].imshow(ov.astype(np.uint8)); ax[1].set_title("SAM 2 maskeleri (kutu istemi)", fontsize=10); ax[1].axis("off")
    for kavram, say in toplam.items():
        ax[2].plot(esikler, [mcc(say[e]['tp'], say[e]['tn'], say[e]['fp'], say[e]['fn']) for e in esikler], "o-", label=f"IL_MCC {kavram}")
    ax[2].set_xlabel("skor eşiği"); ax[2].set_ylabel("görüntü düzeyi MCC"); ax[2].legend(fontsize=9); ax[2].set_ylim(0, 1.02)
    plt.tight_layout(); plt.savefig(CIKTI / "0027_kavram.png", dpi=105); plt.close()
    print("şekil: 0027_kavram.png")


def main():
    from transformers import SamModel, SamProcessor, Sam2VideoModel
    print(f"torch {torch.__version__}, cihaz {CIHAZ}, tohum {SEED}")
    import transformers
    print(f"transformers {transformers.__version__}")
    m1 = SamModel.from_pretrained(SAM1).to(CIHAZ).eval()
    proc1 = SamProcessor.from_pretrained(SAM1)
    v2 = Sam2VideoModel.from_pretrained(SAM2).eval()
    bolum1_2(m1, v2)
    del v2
    bolum3_4(m1, proc1)
    bolum5(m1, proc1)
    del m1
    gc.collect(); (torch.cuda.empty_cache() if torch.cuda.is_available() else None)
    bolum6()
    print(f"\ntepe GPU belleği (süreç): {(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
