"""Ders 0025 — Örnek ve panoptik bölütleme: Mask R-CNN ve PQ.

Bölümler:
  1. RLE maske kodlaması (COCO sütun-öncelikli) sıfırdan; pycocotools ile bayt bayt karşılaştırma;
     RLE üzerinde kesişim ve maske IoU'su (kalabalık kuralı dahil)
  2. Maske kaybı: sınıf başına sigmoid + ikili çapraz entropi; elle örnek, torchvision maskrcnn_loss ile
     karşılaştırma, gradyanın yalnız seçili kanala gitmesi, softmax ile yarışma farkı
  3. RoI maskesini görüntüye yapıştırma (elle örnek, torchvision paste_masks_in_image ile karşılaştırma);
     RoIAlign ve nicemlenmiş RoI ile maske kalitesi (COCO gerçek maskeleri, adım 16 ve 32)
  4. torchvision Mask R-CNN (R50-FPN, COCO_V1): maske başı biçimleri ve parametre sayısı, 300 görüntüde çıkarım;
     maske AP'si: Ders 0014 değerlendiricisinin IoU çekirdeği maske IoU'suyla değiştirilerek, pycocotools ile
  5. PQ: elle örnek, teklik teoremi sayısal denemesi, PQ = SQ x RQ
  6. Panoptik birleştirme (örtüşme çözümü) ve PQ: sentetik sahneler (dokular + şeyler) ve COCO val2017;
     kendi PQ'umuz ile panopticapi karşılaştırması; sıra ve eşik etkisi
  7. Videoda maske IoU'suyla kareler arası eşleme (vtest.avi)

Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0025_ornek_panoptik.py
Tohum sabit. Ders 0014 değerlendiricisi içe aktarılır (yeniden yazılmaz).
"""
import contextlib
import copy
import importlib.util
import io
import json
import os
import shutil
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.models.detection as tvd
from torchvision.ops import roi_align, roi_pool

warnings.filterwarnings("ignore")
KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
GECICI = CIKTI / "0025_gecici"
CIKTI.mkdir(exist_ok=True)
VERI = KOK / "veri"
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GOR = 300
SEED = 0


def bolum(ad):
    print(f"\n=== {ad} ===")


def yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


M14 = yukle("m0014", KOD / "0014_tespit_degerlendirme.py")


# ---------------------------------------------------------------------------------------------
# Bölüm 1: RLE
# ---------------------------------------------------------------------------------------------
def rle_kodla(m):
    """İkili maske (H,W) -> COCO RLE sayıları: sütun-öncelikli (Fortran) akış, 0 ile başlayan koşular."""
    v = np.asarray(m, bool).ravel(order="F")
    if v.size == 0:
        return [0]
    sinir = np.flatnonzero(v[1:] != v[:-1]) + 1
    kes = np.concatenate([[0], sinir, [v.size]])
    sayilar = np.diff(kes).tolist()
    return sayilar if not v[0] else [0] + sayilar


def rle_coz(sayilar, h, w):
    v = np.zeros(h * w, bool)
    poz, deger = 0, False
    for c in sayilar:
        if deger:
            v[poz:poz + c] = True
        poz += c
        deger = not deger
    return v.reshape((h, w), order="F")


def alan_rle(sayilar):
    return int(sum(sayilar[1::2]))


def birler(sayilar):
    poz, aralik = 0, []
    for i, c in enumerate(sayilar):
        if i % 2 == 1 and c > 0:
            aralik.append((poz, poz + c))
        poz += c
    return aralik


def kesisim_rle(a, b):
    """İki RLE'nin kesişim alanı: bire-bir koşu aralıklarının iki işaretçili taranması (çözmeden)."""
    A, B = birler(a), birler(b)
    i = j = t = 0
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if hi > lo:
            t += hi - lo
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return t


def maske_iou_rle(a, b, kalabalik=False):
    k = kesisim_rle(a, b)
    aa, ab = alan_rle(a), alan_rle(b)
    u = aa if kalabalik else aa + ab - k      # pycocotools: kalabalık GT'de payda tespitin alanı
    return k / u if u > 0 else 0.0


def pc_sikistir(sayilar, h, w):
    from pycocotools import mask as mu
    return mu.frPyObjects({"counts": sayilar, "size": [h, w]}, h, w)


# ---------------------------------------------------------------------------------------------
# Bölüm 3: yapıştırma
# ---------------------------------------------------------------------------------------------
def yapistir(p, kutu, H, W):
    """p (m,m) olasılık maskesi, kutu (x0,y0,x1,y1) sürekli. (H,W) olasılık haritası.
    Çıkış piksel merkezi (x+0.5) kutuya oranlanır: u = (x+0.5-x0)/(x1-x0)*m - 0.5; çift doğrusal; kutu dışı 0.
    Maske 1 piksel sıfır dolguyla genişletilir (torchvision ile aynı fikir)."""
    m = p.shape[0]
    x0, y0, x1, y1 = [float(v) for v in kutu]
    pp = np.zeros((m + 2, m + 2), np.float64)
    pp[1:-1, 1:-1] = p
    cik = np.zeros((H, W), np.float64)
    xa, xb = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), W)
    ya, yb = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), H)
    if xb <= xa or yb <= ya:
        return cik
    xs = np.arange(xa, xb) + 0.5
    ys = np.arange(ya, yb) + 0.5
    ux = (xs - x0) / (x1 - x0) * m - 0.5 + 1       # dolgulu dizide konum
    uy = (ys - y0) / (y1 - y0) * m - 0.5 + 1
    icx = (xs >= x0) & (xs <= x1)
    icy = (ys >= y0) & (ys <= y1)
    ix0 = np.clip(np.floor(ux).astype(int), 0, m)
    iy0 = np.clip(np.floor(uy).astype(int), 0, m)
    fx = np.clip(ux - ix0, 0, 1)
    fy = np.clip(uy - iy0, 0, 1)
    v = (pp[np.ix_(iy0, ix0)] * np.outer(1 - fy, 1 - fx) + pp[np.ix_(iy0, ix0 + 1)] * np.outer(1 - fy, fx)
         + pp[np.ix_(iy0 + 1, ix0)] * np.outer(fy, 1 - fx) + pp[np.ix_(iy0 + 1, ix0 + 1)] * np.outer(fy, fx))
    v = v * np.outer(icy, icx)
    cik[ya:yb, xa:xb] = v
    return cik


# ---------------------------------------------------------------------------------------------
# Bölüm 5-6: PQ
# ---------------------------------------------------------------------------------------------
def pq_istat(gt, gt_kat, pr, pr_kat, st):
    """gt, pr: (H,W) segment kimliği haritaları; 0 = boş (GT'de void). gt_kat, pr_kat: {kimlik: sınıf}.
    st: {sınıf: [iou_toplam, TP, FP, FN]} biriktirilir. Eşleşme: aynı sınıf ve IoU > 0,5.
    IoU paydası: |p| + |g| - |p ∩ g| - |p ∩ void| (makale §4.2 void kuralı)."""
    G, P = gt.astype(np.int64), pr.astype(np.int64)
    nP = int(P.max()) + 1
    u, c = np.unique(G * nP + P, return_counts=True)
    ort = {(int(a // nP), int(a % nP)): int(n) for a, n in zip(u, c)}
    ga, pa = defaultdict(int), defaultdict(int)
    for (g, p), n in ort.items():
        ga[g] += n
        pa[p] += n
    gm, pm = set(), set()
    for (g, p), n in ort.items():
        if g == 0 or p == 0 or gt_kat[g] != pr_kat[p]:
            continue
        iou = n / (pa[p] + ga[g] - n - ort.get((0, p), 0))
        if iou > 0.5:
            assert g not in gm and p not in pm, "teklik bozuldu"
            gm.add(g)
            pm.add(p)
            s = st.setdefault(gt_kat[g], [0.0, 0, 0, 0])
            s[0] += iou
            s[1] += 1
    for g, k in gt_kat.items():
        if g not in gm and ga[g] > 0:
            st.setdefault(k, [0.0, 0, 0, 0])[3] += 1
    for p, k in pr_kat.items():
        if p not in pm and pa[p] > 0:
            if ort.get((0, p), 0) / pa[p] > 0.5:       # çoğu void üstünde: yok say
                continue
            st.setdefault(k, [0.0, 0, 0, 0])[2] += 1


def pq_ozet(st, kat_sema, filtre=None):
    """kat_sema: {sınıf: isthing}. filtre: None (hepsi), 1 (şeyler), 0 (dokular). Döner (PQ, SQ, RQ, n)."""
    pq = sq = rq = 0.0
    n = 0
    for k, th in kat_sema.items():
        if filtre is not None and th != filtre:
            continue
        iou, tp, fp, fn = st.get(k, [0.0, 0, 0, 0])
        if tp + fp + fn == 0:
            continue
        n += 1
        d = tp + 0.5 * fp + 0.5 * fn
        pq += iou / d
        sq += iou / tp if tp else 0.0
        rq += tp / d
    return (pq / n, sq / n, rq / n, n) if n else (0.0, 0.0, 0.0, 0)


def birlestir(inst, stuff_harita, H, W, skor_esik=0.5, kalan_esik=0.5, sira="skor"):
    """Panoptik birleştirme. inst: [{'kat','skor','maske'(bool HxW)}]; stuff_harita: (H,W) doku sınıfı (0 = yok).
    Örnekler skora göre azalan (ya da sira='skor_artan' / 'alan') boyanır; önceden boyanan pikseller korunur;
    kalan alan / özgün alan < kalan_esik ise örnek atılır. Boşta kalanlara doku sınıfı yazılır."""
    pan = np.zeros((H, W), np.int32)
    kat = {}
    adaylar = [d for d in inst if d["skor"] >= skor_esik]
    if sira == "skor":
        adaylar.sort(key=lambda d: -d["skor"])
    elif sira == "skor_artan":
        adaylar.sort(key=lambda d: d["skor"])
    elif sira == "alan":
        adaylar.sort(key=lambda d: -int(d["maske"].sum()))
    nid = 1
    for d in adaylar:
        ozgun = int(d["maske"].sum())
        if ozgun == 0:
            continue
        yeni = d["maske"] & (pan == 0)
        if yeni.sum() / ozgun < kalan_esik or yeni.sum() == 0:
            continue
        pan[yeni] = nid
        kat[nid] = d["kat"]
        nid += 1
    for s in np.unique(stuff_harita):
        if s == 0:
            continue
        yer = (stuff_harita == s) & (pan == 0)
        if yer.any():
            pan[yer] = 500 + int(s)
            kat[500 + int(s)] = int(s)
    return pan, kat


def id2rgb(a):
    return np.stack([a % 256, (a // 256) % 256, (a // 65536) % 256], -1).astype(np.uint8)


def panopticapi_pq(gt_listesi, pr_listesi, kat_sema, kok):
    """gt_listesi, pr_listesi: [(pan, {id:kat})]. PNG yazar, panopticapi.evaluation ile PQ hesaplar."""
    from PIL import Image
    from panopticapi.evaluation import pq_compute_single_core
    gk, pk = kok / "gt", kok / "pr"
    gk.mkdir(parents=True, exist_ok=True)
    pk.mkdir(parents=True, exist_ok=True)
    ann = []
    for i, ((g, gc), (p, pc)) in enumerate(zip(gt_listesi, pr_listesi)):
        ad = f"{i:05d}.png"
        Image.fromarray(id2rgb(g.astype(np.int64))).save(gk / ad)
        Image.fromarray(id2rgb(p.astype(np.int64))).save(pk / ad)
        gi = [{"id": k, "category_id": v, "iscrowd": 0, "area": int((g == k).sum())} for k, v in gc.items()]
        pi = [{"id": k, "category_id": v} for k, v in pc.items()]
        ann.append(({"image_id": i, "file_name": ad, "segments_info": gi},
                    {"image_id": i, "file_name": ad, "segments_info": pi}))
    kats = {k: {"isthing": v} for k, v in kat_sema.items()}
    with contextlib.redirect_stdout(io.StringIO()):
        st = pq_compute_single_core(0, ann, str(gk), str(pk), kats)
        ozet = {a: st.pq_average(kats, f)[0] for a, f in (("all", None), ("things", True), ("stuff", False))}
    return ozet


# ---------------------------------------------------------------------------------------------
# Sentetik panoptik sahneler
# ---------------------------------------------------------------------------------------------
SENT_KAT = {1: 0, 2: 0, 3: 0, 11: 1, 12: 1}          # sınıf -> isthing
SENT_AD = {1: "gökyüzü", 2: "çim", 3: "yol", 11: "kişi", 12: "araba"}


def genislet(m, r):
    if r == 0:
        return m
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    if r > 0:
        return (F.max_pool2d(t, 2 * r + 1, 1, r)[0, 0] > 0).numpy()
    return (-F.max_pool2d(-t, 2 * -r + 1, 1, -r)[0, 0] > 0).numpy()


def sahne(rng, H=96, W=128):
    ufuk = int(rng.integers(30, 40))
    yol = int(rng.integers(66, 74))
    arka = np.full((H, W), 1, np.int32)
    arka[ufuk:yol] = 2
    arka[yol:] = 3
    yy, xx = np.mgrid[:H, :W]
    nesneler = []
    for _ in range(int(rng.integers(3, 6))):
        if rng.random() < 0.5:
            r = int(rng.integers(6, 11))
            cx, cy = int(rng.integers(r, W - r)), int(rng.integers(r + 20, H - r))
            nesneler.append((11, (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r))
        else:
            w, h = int(rng.integers(22, 35)), int(rng.integers(12, 19))
            x0, y0 = int(rng.integers(0, W - w)), int(rng.integers(30, H - h))
            nesneler.append((12, (xx >= x0) & (xx < x0 + w) & (yy >= y0) & (yy < y0 + h)))
    pan = np.zeros((H, W), np.int32)
    kat = {}
    for s in (1, 2, 3):
        pan[arka == s] = s
        kat[s] = s
    nid = 100
    for k, m in nesneler:
        pan[m] = nid
        kat[nid] = k
        nid += 1
    kat = {i: k for i, k in kat.items() if (pan == i).any()}
    gorunen = []
    for i, k in kat.items():
        if i >= 100:
            gorunen.append((k, pan == i))
    return pan, kat, arka, gorunen


def sahne_tahmin(rng, arka, gorunen, H=96, W=128):
    """Anlamsal ve örnek tahminlerini gerçekten bozarak üretir (bozmalar rastgele ama tohumlu)."""
    u0 = int((arka[:, 0] == 1).sum())
    y0_ = u0 + int((arka[:, 0] == 2).sum())
    u1, y1_ = u0 + int(rng.integers(-3, 4)), y0_ + int(rng.integers(-3, 4))   # sınır kayması
    sem = np.full_like(arka, 3)
    sem[:u1] = 1
    sem[u1:y1_] = 2
    for _ in range(int(rng.integers(0, 3))):                  # dokuda rastgele yanlış dikdörtgen
        w, h = int(rng.integers(10, 25)), int(rng.integers(6, 14))
        x0, y0 = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
        sem[y0:y0 + h, x0:x0 + w] = int(rng.integers(1, 4))
    inst = []
    for k, m in gorunen:
        if rng.random() < 0.12:                               # kaçırılan nesne (FN)
            continue
        dy, dx = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
        mm = genislet(np.roll(np.roll(m, dy, 0), dx, 1), int(rng.integers(-1, 2)))
        ceza = (abs(dy) + abs(dx)) / 20
        kk = k if rng.random() > 0.1 else (23 - k)            # %10 yanlış sınıf (11 <-> 12)
        sk = float(np.clip(rng.uniform(0.55, 0.99) - ceza, 0.05, 0.99))
        inst.append({"kat": kk, "skor": sk, "maske": mm})
        if rng.random() < 0.25:                               # NMS'den kaçan yinelenen tespit
            mm2 = genislet(np.roll(mm, 1, 1), 0)
            inst.append({"kat": kk, "skor": sk - 0.1, "maske": mm2})
    for _ in range(int(rng.integers(1, 3))):                  # yalancı pozitif
        r = int(rng.integers(5, 9))
        cx, cy = int(rng.integers(r, W - r)), int(rng.integers(r + 20, H - r))
        yy, xx = np.mgrid[:H, :W]
        inst.append({"kat": int(rng.choice([11, 12])), "skor": float(rng.uniform(0.3, 0.8)),
                     "maske": (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r})
    return sem, inst


def renk(pan, kat, harita):
    """Panoptik harita -> RGB (görselleştirme)."""
    rng = np.random.default_rng(3)
    cik = np.zeros(pan.shape + (3,), np.uint8)
    for i in np.unique(pan):
        if i == 0:
            continue
        c = harita.get(kat[i])
        cik[pan == i] = c if c is not None else rng.integers(60, 255, 3)
    return cik


# ---------------------------------------------------------------------------------------------
def main():
    t_bas = time.time()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # ---------- veri
    gt_tum = json.loads((VERI / "coco/annotations/instances_val2017.json").read_text())
    mevcut = sorted(int(p.stem) for p in (VERI / "coco/val2017").glob("*.jpg"))
    IMG = mevcut[:N_GOR]
    imk = set(IMG)
    gt = {"images": [i for i in gt_tum["images"] if i["id"] in imk],
          "annotations": [a for a in gt_tum["annotations"] if a["image_id"] in imk],
          "categories": gt_tum["categories"]}
    del gt_tum
    boyut = {i["id"]: (i["height"], i["width"]) for i in gt["images"]}
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = copy.deepcopy(gt)
        cg.createIndex()
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    print(f"görüntü {len(IMG)}, açıklama {len(gt['annotations'])}, kalabalık {sum(a['iscrowd'] for a in gt['annotations'])}")

    # =========================================================================================
    bolum("1. RLE: elle örnek, pycocotools ile karşılaştırma, RLE üzerinde maske IoU'su")
    M4 = np.array([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [1, 0, 0, 1]], bool)
    print("4x4 maske (satır satır):")
    print(M4.astype(int))
    print("sütun-öncelikli akış :", M4.ravel(order="F").astype(int).tolist())
    c4 = rle_kodla(M4)
    print("RLE sayıları (0 ile başlar):", c4, " toplam", sum(c4), " alan", alan_rle(c4))
    print("çözüm == özgün:", bool((rle_coz(c4, 4, 4) == M4).all()))
    cB = [4, 4, 8]
    print("A birler aralıkları:", birler(c4), " B sayıları", cB, " B birler aralıkları:", birler(cB))
    kA = kesisim_rle(c4, cB)
    print(f"kesişim {kA}, |A|={alan_rle(c4)}, |B|={alan_rle(cB)}, IoU {maske_iou_rle(c4, cB):.4f}; "
          f"kalabalık B için (payda |A|) {maske_iou_rle(c4, cB, True):.4f}; "
          f"pycocotools IoU {mu.iou([pc_sikistir(c4, 4, 4)], [pc_sikistir(cB, 4, 4)], [0])[0, 0]:.4f}")
    ref = mu.encode(np.asfortranarray(M4.astype(np.uint8)))
    print("pycocotools sıkıştırılmış sayılar:", ref["counts"], " bizimki (frPyObjects):", pc_sikistir(c4, 4, 4)["counts"])
    # rastgele maskeler
    esit = 0
    for _ in range(300):
        h, w = int(rng.integers(5, 60)), int(rng.integers(5, 60))
        m = rng.random((h, w)) < rng.uniform(0.05, 0.95)
        a = pc_sikistir(rle_kodla(m), h, w)["counts"]
        b = mu.encode(np.asfortranarray(m.astype(np.uint8)))["counts"]
        esit += int(a == b and (rle_coz(rle_kodla(m), h, w) == m).all())
    print(f"300 rastgele maske: sıkıştırılmış RLE bayt bayt aynı ve çözüm doğru: {esit}/300")
    # gerçek COCO maskeleri
    ornek_ann = [a for a in gt["annotations"]][:400]
    sayac, uzun, pix, runs = 0, 0, 0, []
    for a in ornek_ann:
        h, w = boyut[a["image_id"]]
        m = cg.annToMask(a).astype(bool)
        c = rle_kodla(m)
        sayac += int((rle_coz(c, h, w) == m).all())
        runs.append(len(c))
        pix += m.size
    print(f"400 gerçek COCO maskesi: döngü doğru {sayac}/400; ortalama koşu sayısı {np.mean(runs):.1f}; "
          f"ham {pix / 400:.0f} piksel/maske, RLE {np.mean(runs):.1f} tamsayı/maske")
    # IoU
    fark, n_cift, n_kal = 0.0, 0, 0
    for i in IMG[:120]:
        L = by_img[i]
        h, w = boyut[i]
        if len(L) < 2:
            continue
        ms = [rle_kodla(cg.annToMask(a)) for a in L]
        pr = [pc_sikistir(c, h, w) for c in ms]
        cr = [a["iscrowd"] for a in L]
        ref = mu.iou(pr, pr, cr)                       # d=pr (D), g=pr (G), crowd GT'ye göre
        for p in range(len(L)):
            for q in range(len(L)):
                mine = maske_iou_rle(ms[p], ms[q], bool(cr[q]))
                fark = max(fark, abs(mine - ref[p, q]))
                n_cift += 1
                n_kal += int(cr[q])
    print(f"RLE kesişim IoU, {n_cift} çift ({n_kal} kalabalık-GT çifti): pycocotools farkı en çok {fark:.2e}")

    # =========================================================================================
    bolum("2. Maske kaybı: sınıf başına sigmoid + ikili çapraz entropi")
    # elle örnek: K=2 sınıf, 2x2 maske, gerçek sınıf k=1
    a0 = torch.tensor([[0.5, -1.0], [2.0, 0.0]])
    a1 = torch.tensor([[1.0, -2.0], [0.5, -0.5]])
    hedef = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    lg = torch.stack([a0, a1])[None].requires_grad_(True)           # (1,K=2,2,2)
    sig = torch.sigmoid(lg[0, 1])
    pik = -(hedef * torch.log(sig) + (1 - hedef) * torch.log(1 - sig))
    print("sınıf 1 logit  :", lg[0, 1].detach().flatten().tolist())
    print("sigmoid        :", [round(v, 6) for v in sig.detach().flatten().tolist()])
    print("hedef          :", hedef.flatten().tolist())
    print("piksel kaybı   :", [round(v, 6) for v in pik.detach().flatten().tolist()])
    L = pik.mean()
    print(f"L_mask = ortalama = {L.item():.6f}  (PyTorch BCE-logits: "
          f"{F.binary_cross_entropy_with_logits(lg[0, 1], hedef).item():.6f})")
    L.backward()
    print("gradyan sınıf 0 kanalı:", lg.grad[0, 0].flatten().tolist(), "  sınıf 1 kanalı:",
          [round(v, 6) for v in lg.grad[0, 1].flatten().tolist()])
    print("gradyan = (sigmoid - hedef)/4 :", [round(v, 6) for v in ((sig - hedef) / 4).detach().flatten().tolist()])
    # softmax ile yarışma
    lg2 = torch.stack([a0, a1])[None].clone().requires_grad_(True)
    Ls = F.cross_entropy(lg2, hedef.long()[None])                     # piksel başına softmax; hedef sınıf: 1 (nesne) ya da 0
    Ls.backward()
    print(f"softmax kaybı (piksel başına 2 sınıf, ortalama) {Ls.item():.6f}")
    print("softmax (sınıf yarışması) olasılığı sınıf 0, piksel başına:",
          [round(v, 6) for v in torch.softmax(lg2[0], dim=0)[0].detach().flatten().tolist()])
    print("softmax kaybında sınıf 0 kanalı gradyanı (sıfır değil):",
          [round(v, 6) for v in lg2.grad[0, 0].flatten().tolist()])
    # torchvision maskrcnn_loss ile karşılaştırma
    from torchvision.models.detection.roi_heads import maskrcnn_loss
    g = torch.Generator().manual_seed(SEED)
    Himg, Wimg, G, P, K = 120, 160, 3, 6, 91
    gtm = torch.zeros(G, Himg, Wimg)
    for j in range(G):
        gtm[j, 10 + 15 * j:60 + 15 * j, 20 + 20 * j:90 + 20 * j] = 1
    gtl = torch.tensor([1, 17, 44])
    prop = torch.tensor([[18, 8, 88, 58], [30, 22, 110, 80], [50, 40, 150, 100],
                         [20, 12, 80, 64], [42, 30, 100, 80], [60, 50, 140, 110]], dtype=torch.float32)
    eid = torch.tensor([0, 1, 2, 0, 1, 2])
    logit = torch.randn(P, K, 28, 28, generator=g)
    ref_kayip = maskrcnn_loss(logit, [prop], [gtm], [gtl], [eid])
    hedefler = roi_align(gtm[eid][:, None], torch.cat([torch.arange(P)[:, None].float(), prop], 1), (28, 28), 1.0)[:, 0]
    # roi_align ile (P,1,H,W) girdiye (P,5) kutu: i. kutu i. görüntüye bakar
    kendi = F.binary_cross_entropy_with_logits(logit[torch.arange(P), gtl[eid]], hedefler)
    print(f"torchvision maskrcnn_loss {ref_kayip.item():.8f}  kendi (seçili kanal BCE) {kendi.item():.8f}  "
          f"fark {abs(ref_kayip.item() - kendi.item()):.2e}")
    # seçili kanal dışına gradyan
    logit.requires_grad_(True)
    maskrcnn_loss(logit, [prop], [gtm], [gtl], [eid]).backward()
    gradyan_mutlak = logit.grad.abs().sum(dim=(2, 3))                  # (P,K)
    sec = torch.zeros(P, K, dtype=torch.bool)
    sec[torch.arange(P), gtl[eid]] = True
    print(f"seçili kanal gradyan toplamı {gradyan_mutlak[sec].sum().item():.4f}, "
          f"diğer {K - 1} kanalın toplamı {gradyan_mutlak[~sec].sum().item():.1f}")
    print(f"hedef değerleri: en küçük {hedefler.min().item():.3f}, en büyük {hedefler.max().item():.3f} "
          f"(torchvision hedefi eşiklemez; roi_align çıktısı sürekli)")

    # =========================================================================================
    bolum("3. Yapıştırma ve RoIAlign / nicemleme")
    p1 = np.array([0.2, 0.9, 0.8, 0.1])
    print("1B elle örnek: m=4 satır olasılığı", p1.tolist(), " kutu x0=0, x1=8")
    # 1B yapıştırma: u = (x+0.5)/8*4 - 0.5 = x/2 - 0.25; dolgulu dizide +1
    pp1 = np.concatenate([[0], p1, [0]])
    satir = []
    for x in range(8):
        u = x / 2 - 0.25 + 1
        i0 = int(np.floor(u))
        f = u - i0
        satir.append((1 - f) * pp1[i0] + f * pp1[i0 + 1])
        print(f"  x={x}: u={u - 1:+.2f}  i0={i0 - 1:+d}  f={f:.2f}  -> {satir[-1]:.4f}")
    print("eşik 0.5 sonrası:", (np.array(satir) > 0.5).astype(int).tolist())
    print("kod (2B, satır 3):", np.round(yapistir(np.outer(np.ones(4), p1), (0, 0, 8, 8), 8, 8)[3], 4).tolist())

    print("nicemleme formülü: kayma d için IoU = (w-d)/(w+d); w=64")
    for d_ in (5.3, 8.0):
        print(f"  d={d_}: IoU {(64 - d_) / (64 + d_):.4f}")
    print(f"  kutu [37.3, 101.3], adım 16: [37.3/16]={round(37.3 / 16)} -> {16 * round(37.3 / 16)}; "
          f"[101.3/16]={round(101.3 / 16)} -> {16 * round(101.3 / 16)}")
    # RoIAlign / nicemleme deneyi (gerçek COCO maskeleri)
    secili = []
    for a in gt["annotations"]:
        if a["iscrowd"] == 0 and a["bbox"][2] >= 16 and a["bbox"][3] >= 16:
            secili.append(a)
    secili = secili[:600]
    sonuc = {}
    ornek_goster = None
    for stride in (16, 32):
        iouM = {"RoIAlign": [], "Nicemli RoI + çift doğrusal": [], "RoIPool (maks)": []}
        boyut_ad = []
        for a in secili:
            h, w = boyut[a["image_id"]]
            m = cg.annToMask(a).astype(np.float32)
            x0, y0, bw, bh = a["bbox"]
            kutu = torch.tensor([[0, x0, y0, x0 + bw, y0 + bh]], dtype=torch.float32)
            ozel = F.avg_pool2d(torch.from_numpy(m)[None, None], stride, ceil_mode=True)
            kq = kutu.clone()
            kq[:, 1:] = torch.round(kq[:, 1:] / stride) * stride
            cikislar = {"RoIAlign": roi_align(ozel, kutu, (28, 28), 1 / stride, 2, True)[0, 0],
                        "Nicemli RoI + çift doğrusal": roi_align(ozel, kq, (28, 28), 1 / stride, 2, True)[0, 0],
                        "RoIPool (maks)": roi_pool(ozel, kutu, (28, 28), 1 / stride)[0, 0]}
            kt = (x0, y0, x0 + bw, y0 + bh)
            for ad, c in cikislar.items():
                pm = yapistir(c.numpy().astype(np.float64), kt, h, w) > 0.5
                k_ = (pm & (m > 0)).sum()
                u_ = (pm | (m > 0)).sum()
                iouM[ad].append(k_ / u_ if u_ else 0.0)
            boyut_ad.append(a["area"])
            if stride == 16 and ornek_goster is None and 40 * 40 < a["area"] < 90 * 90 and bw > 40 and bh > 40:
                ornek_goster = (m[int(y0):int(y0 + bh) + 1, int(x0):int(x0 + bw) + 1],
                                {ad: c.numpy() for ad, c in cikislar.items()}, (x0, y0, bw, bh), h, w, a)
        ar = np.array(boyut_ad)
        sonuc[stride] = {ad: np.array(v) for ad, v in iouM.items()}
        print(f"adım {stride}: {len(secili)} gerçek maske (kutu en az 16x16), RoI maskesi 28x28, eşik 0.5")
        for ad, v in sonuc[stride].items():
            print(f"  {ad:30s} ort IoU {v.mean():.4f}  küçük(<32²) {v[ar < 1024].mean():.4f} "
                  f"(n={int((ar < 1024).sum())})  orta {v[(ar >= 1024) & (ar < 9216)].mean():.4f} "
                  f"(n={int(((ar >= 1024) & (ar < 9216)).sum())})  büyük {v[ar >= 9216].mean():.4f} (n={int((ar >= 9216).sum())})")
    # Şekil 1: yapıştırma kalitesi
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
    if ornek_goster:
        m, cik, (x0, y0, bw, bh), h, w, a = ornek_goster
        ax[0].imshow(m, cmap="gray"); ax[0].set_title("gerçek maske (kutu içi)")
        for k, (ad, c) in enumerate(cik.items()):
            ax[1 + k].imshow(c, cmap="viridis", vmin=0, vmax=1); ax[1 + k].set_title(f"{ad}\n28x28, adım 16", fontsize=9)
    for k in range(4):
        ax[k].axis("off")
    ad_l = list(sonuc[16].keys())
    xs = np.arange(len(ad_l))
    ax[4].bar(xs - 0.2, [sonuc[16][a].mean() for a in ad_l], 0.4, label="adım 16")
    ax[4].bar(xs + 0.2, [sonuc[32][a].mean() for a in ad_l], 0.4, label="adım 32")
    ax[4].set_xticks(xs); ax[4].set_xticklabels(["RoIAlign", "nicemli RoI", "RoIPool"], fontsize=8)
    ax[4].set_ylabel("yapıştırılmış maskenin ort. IoU'su"); ax[4].set_ylim(0, 1); ax[4].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(CIKTI / "0025_roialign_nicemleme.png", dpi=110); plt.close()

    # =========================================================================================
    bolum("4. torchvision Mask R-CNN: biçimler, çıkarım, maske AP'si")
    model = tvd.maskrcnn_resnet50_fpn(weights=tvd.MaskRCNN_ResNet50_FPN_Weights.COCO_V1).eval().to(CIHAZ)
    rh = model.roi_heads
    toplam = sum(p.numel() for p in model.parameters())
    pm_h = sum(p.numel() for p in rh.mask_head.parameters())
    pm_p = sum(p.numel() for p in rh.mask_predictor.parameters())
    print(f"toplam parametre {toplam:,}; maske başı (4 evrişim) {pm_h:,}; maske tahmincisi (dönüşlü evrişim + 1x1) {pm_p:,}")
    print("maske RoIAlign:", rh.mask_roi_pool.output_size, "örnekleme", rh.mask_roi_pool.sampling_ratio,
          "; maske çözünürlüğü: 14x14 -> 28x28; sınıf sayısı", rh.mask_predictor.mask_fcn_logits.out_channels)
    from PIL import Image

    def oku(i):
        return torch.from_numpy(np.array(Image.open(VERI / f"coco/val2017/{i:012d}.jpg").convert("RGB"))).permute(2, 0, 1)

    # tek görüntüde ayrıntılı ilerleme (nesne sayısı >= 3)
    gor0 = next(i for i in IMG if sum(1 for a in by_img[i] if not a["iscrowd"]) >= 3 and boyut[i][0] * boyut[i][1] > 300000)
    x0img = oku(gor0).float().div(255).to(CIHAZ)
    with torch.no_grad():
        il, _ = model.transform([x0img]), None
        imgs = il[0]
        feats = model.backbone(imgs.tensors)
        props, _ = model.rpn(imgs, feats)
        det, _ = rh(feats, props, imgs.image_sizes)
        d = det[0]
        if len(d["boxes"]):
            mf = rh.mask_roi_pool(feats, [d["boxes"]], imgs.image_sizes)
            lgt = rh.mask_predictor(rh.mask_head(mf))
    print(f"görüntü {gor0}: dönüştürülmüş boyut {tuple(imgs.tensors.shape[-2:])}, öneri {len(props[0])}, tespit {len(d['boxes'])}")
    print(f"  maske RoI öznitelikleri {tuple(mf.shape)} -> maske logitleri {tuple(lgt.shape)}")
    secim = lgt[torch.arange(len(d['labels'])), d['labels']].sigmoid()[:, :, :].cpu().numpy()
    Ht, Wt = imgs.tensors.shape[-2:]
    from torchvision.models.detection.roi_heads import paste_masks_in_image
    tv_tum = paste_masks_in_image(d["masks"], d["boxes"], (Ht, Wt))[:, 0].cpu().numpy()
    print(f"  roi_heads çıktısı d['masks']: {tuple(d['masks'].shape)} (28x28 olasılık; yapıştırma sonra, postprocess'te)")
    farklar, iouler = [], []
    for j in range(len(d["boxes"])):
        kendi_p = yapistir(d["masks"][j, 0].cpu().numpy().astype(np.float64), d["boxes"][j].cpu().numpy(), Ht, Wt)
        tv = tv_tum[j]
        a_, b_ = kendi_p > 0.5, tv > 0.5
        iouler.append((a_ & b_).sum() / max((a_ | b_).sum(), 1))
        farklar.append(np.abs(kendi_p - tv).mean())
    print(f"  kendi yapıştırma ile torchvision paste_masks_in_image: {len(iouler)} maske, ikili maske IoU ort {np.mean(iouler):.4f} "
          f"en düşük {np.min(iouler):.4f}; piksel olasılığı ort mutlak fark {np.mean(farklar):.5f}")
    kb = d["boxes"].cpu().numpy()
    kenar = np.sqrt((kb[:, 2] - kb[:, 0]) * (kb[:, 3] - kb[:, 1]))
    iouler = np.array(iouler)
    for lo, hi in ((0, 32), (32, 96), (96, 1e9)):
        k_ = (kenar >= lo) & (kenar < hi)
        print(f"    kutu geometrik kenarı [{lo:g}, {hi:g}): {int(k_.sum()):3d} maske, ort IoU {iouler[k_].mean() if k_.any() else float('nan'):.4f}")

    t0 = time.time()
    tahm = {}
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for n, i in enumerate(IMG):
            x = oku(i).float().div(255).to(CIHAZ)
            r = model([x])[0]
            mk = (r["masks"][:, 0] > 0.5).cpu().numpy()
            tahm[i] = dict(kutu=r["boxes"].cpu().numpy(), skor=r["scores"].cpu().numpy(),
                           kat=r["labels"].cpu().numpy(), rle=[rle_kodla(m) for m in mk])
            if n == 0:
                ilk = (i, r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), r["labels"].cpu().numpy(), mk)
    sure = time.time() - t0
    print(f"{N_GOR} görüntü çıkarım + yapıştırma + RLE: {sure:.1f} s ({1000 * sure / N_GOR:.0f} ms/görüntü); "
          f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    n_det = sum(len(v["skor"]) for v in tahm.values())
    print(f"toplam tespit {n_det} (görüntü başına {n_det / N_GOR:.1f}); score_thresh 0.05, en çok 100")

    # --- maske AP
    GT_RLE, GT_ALAN = [], []
    gt_m = {"images": gt["images"], "categories": gt["categories"], "annotations": []}
    for a in gt["annotations"]:
        c = rle_kodla(cg.annToMask(a))
        GT_RLE.append(c)
        GT_ALAN.append(alan_rle(c))
        gt_m["annotations"].append(dict(id=a["id"], image_id=a["image_id"], category_id=a["category_id"],
                                        iscrowd=a["iscrowd"], area=a["area"], bbox=[len(GT_RLE) - 1, 0, 1, 1]))
    DT_RLE, DT_ALAN, dets_m, dets_b = [], [], [], []
    for i, v in tahm.items():
        for kb, s, k, c in zip(v["kutu"], v["skor"], v["kat"], v["rle"]):
            DT_RLE.append(c)
            DT_ALAN.append(alan_rle(c))
            dets_m.append(dict(image_id=i, category_id=int(k), score=float(s), bbox=[len(DT_RLE) - 1, 0, max(DT_ALAN[-1], 1e-9), 1]))
            dets_b.append(dict(image_id=i, category_id=int(k), score=float(s),
                               bbox=[float(kb[0]), float(kb[1]), float(kb[2] - kb[0]), float(kb[3] - kb[1])]))
    GT_ALAN = np.array(GT_ALAN)

    def maske_iou(d, g, kal):
        cik = np.zeros((len(d), len(g)))
        di = d[:, 0].astype(int)
        gi = g[:, 0].astype(int)
        for p, a in enumerate(di):
            for q, b in enumerate(gi):
                k = kesisim_rle(DT_RLE[a], GT_RLE[b])
                u = DT_ALAN[a] if kal[q] else DT_ALAN[a] + GT_ALAN[b] - k
                cik[p, q] = k / u if u > 0 else 0.0
        return cik

    orijinal = M14.coco_bbox_iou
    t0 = time.time()
    M14.coco_bbox_iou = maske_iou
    try:
        ap_m = M14.coco_degerlendir(gt_m, dets_m, img_ids=IMG)["stats"]
    finally:
        M14.coco_bbox_iou = orijinal
    t_kendi = time.time() - t0
    ap_b = M14.coco_degerlendir(gt, dets_b, img_ids=IMG)["stats"]
    # pycocotools
    with contextlib.redirect_stdout(io.StringIO()):
        cd = cg.loadRes([dict(image_id=d["image_id"], category_id=d["category_id"], score=d["score"],
                              segmentation=pc_sikistir(DT_RLE[d["bbox"][0]], *boyut[d["image_id"]])) for d in dets_m])
        ev = COCOeval(cg, cd, "segm")
        ev.params.imgIds = IMG
        t0 = time.time()
        ev.evaluate(); ev.accumulate(); ev.summarize()
        t_pc = time.time() - t0
        cdb = cg.loadRes([dict(image_id=d["image_id"], category_id=d["category_id"], score=d["score"], bbox=d["bbox"]) for d in dets_b])
        evb = COCOeval(cg, cdb, "bbox")
        evb.params.imgIds = IMG
        evb.evaluate(); evb.accumulate(); evb.summarize()
    ad = M14.OZET_ADLARI
    print(f"{'ölçüt':28s} {'maske kendi':>11s} {'maske pycoco':>12s} | {'kutu kendi':>10s} {'kutu pycoco':>11s}")
    for k in range(12):
        print(f"{ad[k]:28s} {ap_m[k]:11.4f} {ev.stats[k]:12.4f} | {ap_b[k]:10.4f} {evb.stats[k]:11.4f}")
    print(f"en büyük fark: maske {np.abs(ap_m - ev.stats).max():.2e}, kutu {np.abs(ap_b - evb.stats).max():.2e}; "
          f"süre: kendi (RLE, çözmeden) {t_kendi:.1f} s, pycocotools {t_pc:.1f} s")

    # =========================================================================================
    bolum("5. PQ: elle örnek ve teklik teoremi")
    # 1B şerit: genişlik 60; her piksel bir segmentte (void yok): 9 numaralı "zemin" dokusu kalanı kaplar
    Wt1 = 60
    gt1 = np.full((1, Wt1), 9, np.int32)
    pr1 = np.full((1, Wt1), 9, np.int32)
    gseg = {1: (0, 10), 2: (12, 18), 3: (20, 24)}
    gkat = {1: 11, 2: 11, 3: 11, 9: 1}
    pseg = {1: (2, 12), 2: (14, 20), 3: (20, 23), 4: (30, 35)}
    pkat = {1: 11, 2: 11, 3: 11, 4: 11, 9: 1}
    for k, (a, b) in gseg.items():
        gt1[0, a:b] = k
    for k, (a, b) in pseg.items():
        pr1[0, a:b] = k
    print("GT :", {k: f"[{a},{b})" for k, (a, b) in gseg.items()}, "+ zemin(9) kalan; sınıf", gkat)
    print("Tah:", {k: f"[{a},{b})" for k, (a, b) in pseg.items()}, "+ zemin(9) kalan; sınıf", pkat)
    for g_, p_ in [(1, 1), (2, 2), (3, 3), (9, 9)]:
        a = set(np.flatnonzero(gt1[0] == g_).tolist()); b = set(np.flatnonzero(pr1[0] == p_).tolist())
        print(f"  IoU(g{g_}, p{p_}) = {len(a & b)}/{len(a | b)} = {len(a & b) / len(a | b):.4f}")
    st = {}
    pq_istat(gt1, gkat, pr1, pkat, st)
    for k in (11, 1):
        iou, tp, fp, fn = st[k]
        print(f"  sınıf {k}: TP={tp} FP={fp} FN={fn} toplamIoU={iou:.4f}  PQ={iou / (tp + .5 * fp + .5 * fn):.4f} "
              f"SQ={iou / tp:.4f} RQ={tp / (tp + .5 * fp + .5 * fn):.4f}")
    o = pq_ozet(st, {11: 1, 1: 0})
    print(f"  ortalama (iki sınıf): PQ={o[0]:.4f} SQ={o[1]:.4f} RQ={o[2]:.4f}; "
          f"şeyler PQ {pq_ozet(st, {11: 1, 1: 0}, 1)[0]:.4f}, dokular PQ {pq_ozet(st, {11: 1, 1: 0}, 0)[0]:.4f}")
    print(f"  ortalama SQ x ortalama RQ = {o[1] * o[2]:.4f}  (ortalama PQ = {o[0]:.4f}: eşit değil)")
    # panopticapi ile aynı örnek
    kok = GECICI / "elle"
    ap_el = panopticapi_pq([(gt1, gkat)], [(pr1, pkat)], {11: 1, 1: 0}, kok)
    print(f"  panopticapi: PQ {ap_el['all']['pq']:.4f} SQ {ap_el['all']['sq']:.4f} RQ {ap_el['all']['rq']:.4f}")
    # teklik teoremi: örtüşmesiz tahmin
    ihlal, enb_toplam, ort_var, cift_var = 0, 0.0, 0, 0
    for _ in range(20000):
        N = 60
        etiket = rng.integers(0, 4, N)                         # 0..3: p1, p2, p3 ve boş
        if rng.random() < 0.5:
            g = rng.random(N) < rng.uniform(0.15, 0.7)
        else:                                                   # g, p1 ∪ p2'ye yakın: toplam 1'e dayanır
            g = ((etiket == 0) | (etiket == 1)) ^ (rng.random(N) < rng.uniform(0.0, 0.15))
        P_ = [(etiket == k) for k in (0, 1, 2)]                # ayrık tahmin segmentleri
        ious = [(p & g).sum() / max((p | g).sum(), 1) for p in P_]
        sayi = sum(i > 0.5 for i in ious)
        ihlal += int(sayi > 1)
        enb_toplam = max(enb_toplam, ious[0] + ious[1])
        # örtüşen tahmin: p2 = p1'in kopyası
        i2 = [(P_[0] & g).sum() / max((P_[0] | g).sum(), 1)] * 2
        cift_var += int(i2[0] > 0.5)
    print(f"teklik: 20000 rastgele (g, ayrık p1..p3) denemede IoU>0.5 olan tahmin sayısı 1'i aştı: {ihlal} kez; "
          f"IoU(p1,g)+IoU(p2,g) en büyük değer {enb_toplam:.4f} (kanıt: <= 1)")
    print(f"karşı örnek (örtüşen tahmin, p2 = p1 kopyası): g ile IoU>0.5 olan iki tahmin {cift_var} denemede")

    # =========================================================================================
    bolum("6. Panoptik birleştirme ve PQ")
    # --- sentetik
    N_S = 150
    gt_l, pr_l, gt_s, pr_s = [], [], [], []
    sahneler = []
    for _ in range(N_S):
        pan, kat, arka, gor = sahne(rng)
        sem, inst = sahne_tahmin(rng, arka, gor)
        sahneler.append((pan, kat, arka, gor, sem, inst))
    kat_sema = SENT_KAT

    def sent_pq(**kw):
        st = {}
        for pan, kat, arka, gor, sem, inst in sahneler:
            pp, pk = birlestir(inst, sem, *pan.shape, **kw)
            pq_istat(pan, kat, pp, pk, st)
        return st
    st_s = sent_pq()
    for ad, f in (("hepsi", None), ("şeyler", 1), ("dokular", 0)):
        o = pq_ozet(st_s, kat_sema, f)
        print(f"sentetik {N_S} sahne, {ad:8s}: PQ {o[0]:.4f}  SQ {o[1]:.4f}  RQ {o[2]:.4f}  (sınıf sayısı {o[3]})")
    for k in (1, 2, 3, 11, 12):
        iou, tp, fp, fn = st_s[k]
        print(f"   sınıf {k:2d} {SENT_AD[k]:8s}: TP {tp:4d} FP {fp:3d} FN {fn:3d}  SQ {iou / max(tp, 1):.4f}  RQ {tp / (tp + .5 * fp + .5 * fn):.4f}  PQ {iou / (tp + .5 * fp + .5 * fn):.4f}")
    # panopticapi ile 40 sahne
    a_gt, a_pr = [], []
    for pan, kat, arka, gor, sem, inst in sahneler[:40]:
        pp, pk = birlestir(inst, sem, *pan.shape)
        a_gt.append((pan, kat)); a_pr.append((pp, pk))
    stx = {}
    for (g, gc), (p, pc) in zip(a_gt, a_pr):
        pq_istat(g, gc, p, pc, stx)
    ap_s = panopticapi_pq(a_gt, a_pr, kat_sema, GECICI / "sentetik")
    print("kendi PQ ve panopticapi, 40 sahne:")
    for ad, f, kx in (("hepsi", None, "all"), ("şeyler", 1, "things"), ("dokular", 0, "stuff")):
        o = pq_ozet(stx, kat_sema, f)
        r = ap_s[kx]
        print(f"   {ad:8s}: kendi PQ {o[0]:.6f} SQ {o[1]:.6f} RQ {o[2]:.6f} | panopticapi PQ {r['pq']:.6f} SQ {r['sq']:.6f} RQ {r['rq']:.6f}"
              f" | en büyük fark {max(abs(o[0] - r['pq']), abs(o[1] - r['sq']), abs(o[2] - r['rq'])):.1e}")
    # örtüşme çözümü etkisi
    print("birleştirme kuralı etkisi (sentetik 150 sahne, şeyler PQ / dokular PQ / tüm PQ):")
    for ad, kw in (("skora göre azalan, kalan>=0.5 (varsayılan)", {}),
                   ("skora göre artan", dict(sira="skor_artan")),
                   ("alana göre azalan", dict(sira="alan")),
                   ("kalan eşiği yok (0)", dict(kalan_esik=0.0)),
                   ("kalan>=0.8", dict(kalan_esik=0.8)),
                   ("skor eşiği 0.3", dict(skor_esik=0.3)),
                   ("skor eşiği 0.8", dict(skor_esik=0.8))):
        s_ = sent_pq(**kw)
        o1, o0, oa = pq_ozet(s_, kat_sema, 1), pq_ozet(s_, kat_sema, 0), pq_ozet(s_, kat_sema)
        print(f"   {ad:45s}: şeyler {o1[0]:.4f} (RQ {o1[2]:.4f})  dokular {o0[0]:.4f}  tümü {oa[0]:.4f}")
    # yinelenen tespit: kalan eşiği olmadan
    # Şekil 2: bir sahne
    pan, kat, arka, gor, sem, inst = sahneler[3]
    pp, pk = birlestir(inst, sem, *pan.shape)
    harita = {1: (135, 190, 235), 2: (120, 190, 110), 3: (140, 140, 140), 11: (230, 130, 60), 12: (80, 90, 200)}
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
    ax[0].imshow(renk(pan, kat, harita)); ax[0].set_title("gerçek panoptik")
    ax[1].imshow(np.array([harita[v] for v in range(1, 4)], np.uint8)[sem - 1]); ax[1].set_title("anlamsal tahmin (doku)")
    ov = np.zeros(pan.shape + (3,), np.uint8)
    for d in sorted(inst, key=lambda d: d["skor"]):
        ov[d["maske"]] = harita[d["kat"]]
    ax[2].imshow(ov); ax[2].set_title("örnek tahminleri (örtüşür; skora göre)")
    ax[3].imshow(renk(pp, pk, harita)); ax[3].set_title("birleştirilmiş panoptik")
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0025_panoptik_sentetik.png", dpi=110); plt.close()

    # --- COCO val2017: GT panoptik = örnek maskeleri (alan azalan boyanır) + tek doku "arka plan" (200); kalabalık = void
    ARKA = 200
    cats = {c["id"]: 1 for c in gt["categories"]}
    cats[ARKA] = 0
    gt_pan, gt_kat_l, pr_pan, pr_kat_l = [], [], [], []
    gt_mask_list = {}
    for i in IMG:
        h, w = boyut[i]
        pan = np.zeros((h, w), np.int32)
        kat = {}
        liste = [a for a in by_img[i] if not a["iscrowd"]]
        liste.sort(key=lambda a: -a["area"])
        mk = {}
        for n, a in enumerate(liste, 1):
            m = cg.annToMask(a).astype(bool)
            pan[m] = n
            kat[n] = a["category_id"]
        kal = np.zeros((h, w), bool)
        for a in by_img[i]:
            if a["iscrowd"]:
                kal |= cg.annToMask(a).astype(bool)
        pan[kal] = 0
        bos = (pan == 0) & ~kal
        pan[bos] = 500
        kat[500] = ARKA
        for n in list(kat):
            if not (pan == n).any():
                del kat[n]
        gt_pan.append(pan.astype(np.int16)); gt_kat_l.append(kat)
    v_inst = {}
    for i in IMG:
        h, w = boyut[i]
        v = tahm[i]
        v_inst[i] = [(int(k), float(s), c) for k, s, c in zip(v["kat"], v["skor"], v["rle"])]

    def coco_pq(**kw):
        st = {}
        out = []
        for n, i in enumerate(IMG):
            h, w = boyut[i]
            lst = [{"kat": k, "skor": sk, "maske": rle_coz(c, h, w)} for k, sk, c in v_inst[i]]
            pp, pk = birlestir(lst, np.full((h, w), ARKA, np.int32), h, w, **kw)
            out.append((pp.astype(np.int16), pk))
            pq_istat(gt_pan[n], gt_kat_l[n], pp, out[-1][1], st)
        return st, out
    st_c, out_c = coco_pq()
    for ad, f in (("hepsi", None), ("şeyler", 1), ("dokular", 0)):
        o = pq_ozet(st_c, cats, f)
        print(f"COCO {N_GOR} görüntü (Mask R-CNN, skor>=0.5), {ad:8s}: PQ {o[0]:.4f}  SQ {o[1]:.4f}  RQ {o[2]:.4f}  (sınıf {o[3]})")
    tp_t = sum(v[1] for k, v in st_c.items() if k != ARKA); fp_t = sum(v[2] for k, v in st_c.items() if k != ARKA)
    fn_t = sum(v[3] for k, v in st_c.items() if k != ARKA)
    print(f"  şeyler toplamı: TP {tp_t}, FP {fp_t}, FN {fn_t}; arka plan: TP {st_c[ARKA][1]}, FP {st_c[ARKA][2]}, FN {st_c[ARKA][3]}")
    gl = [(gt_pan[n], gt_kat_l[n]) for n in range(N_GOR)]
    ap_c = panopticapi_pq(gl, out_c, cats, GECICI / "coco")
    print("kendi PQ ve panopticapi (COCO alt kümesi, aynı girdi):")
    for ad, f, kx in (("hepsi", None, "all"), ("şeyler", 1, "things"), ("dokular", 0, "stuff")):
        o = pq_ozet(st_c, cats, f)
        r = ap_c[kx]
        print(f"   {ad:8s}: kendi PQ {o[0]:.6f} SQ {o[1]:.6f} RQ {o[2]:.6f} | panopticapi PQ {r['pq']:.6f} SQ {r['sq']:.6f} RQ {r['rq']:.6f}"
              f" | en büyük fark {max(abs(o[0] - r['pq']), abs(o[1] - r['sq']), abs(o[2] - r['rq'])):.1e}")
    print("COCO üzerinde birleştirme kuralı etkisi (şeyler PQ / RQ / SQ, tümü PQ):")
    for ad, kw in (("skor>=0.5, azalan skor, kalan>=0.5", {}),
                   ("skor>=0.5, artan skor", dict(sira="skor_artan")),
                   ("skor>=0.5, kalan eşiği yok", dict(kalan_esik=0.0)),
                   ("skor>=0.3", dict(skor_esik=0.3)),
                   ("skor>=0.7", dict(skor_esik=0.7))):
        s_, _ = coco_pq(**kw)
        o1, oa = pq_ozet(s_, cats, 1), pq_ozet(s_, cats)
        print(f"   {ad:38s}: şeyler PQ {o1[0]:.4f} RQ {o1[2]:.4f} SQ {o1[1]:.4f}  tümü {oa[0]:.4f}")
    # örtüşme istatistiği
    ort_say, ort_alan, tam = 0, 0.0, 0
    for i in IMG:
        ms = [rle_coz(c, *boyut[i]) for k, sk, c in v_inst[i] if sk >= 0.5]
        if len(ms) > 1:
            say = np.sum(ms, axis=0)
            ort_say += int((say > 1).any())
            ort_alan += float((say > 1).sum()) / max(float((say > 0).sum()), 1)
            tam += 1
    print(f"örnek maskeleri (skor>=0.5) en az bir piksel örtüşen görüntü: {ort_say}/{tam}; "
          f"birleşim içinde çoklu kapsanan piksel oranı ort {ort_alan / max(tam, 1):.4f}")
    # Şekil 3: gerçek görüntü
    from PIL import Image as PI
    i0, kb0, sk0, kt0, mk0 = ilk
    h0, w0 = boyut[i0]
    img0 = np.array(PI.open(VERI / f"coco/val2017/{i0:012d}.jpg").convert("RGB"))
    n0 = IMG.index(i0)
    ov = img0.copy()
    rr = np.random.default_rng(1)
    cmap_ = {}
    for j in range(len(sk0)):
        if sk0[j] >= 0.5:
            c = rr.integers(40, 255, 3)
            ov[mk0[j]] = (0.45 * ov[mk0[j]] + 0.55 * c).astype(np.uint8)
    pan_img = np.zeros((h0, w0, 3), np.uint8)
    for n_id in np.unique(out_c[n0][0]):
        pan_img[out_c[n0][0] == n_id] = rr.integers(50, 255, 3) if n_id != 500 + ARKA else (40, 40, 40)
    gt_img = np.zeros((h0, w0, 3), np.uint8)
    for n_id in np.unique(gt_pan[n0]):
        gt_img[gt_pan[n0] == n_id] = rr.integers(50, 255, 3) if n_id not in (0, 500) else ((0, 0, 0) if n_id == 0 else (40, 40, 40))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].imshow(ov); ax[0].set_title(f"Mask R-CNN örnek maskeleri (skor>=0.5), görüntü {i0}")
    ax[1].imshow(pan_img); ax[1].set_title("birleştirilmiş panoptik (koyu: arka plan)")
    ax[2].imshow(gt_img); ax[2].set_title("gerçek panoptik (örnek maskelerinden)")
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0025_maske_rcnn_panoptik.png", dpi=100); plt.close()

    # =========================================================================================
    bolum("7. Videoda maske IoU'suyla kareler arası eşleme (vtest.avi)")
    import cv2
    cap = cv2.VideoCapture(str(KOK.parent / "asama-4/veri/opencv/vtest.avi"))
    kareler = []
    while len(kareler) < 40:
        ok, fr = cap.read()
        if not ok:
            break
        kareler.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    vm = []
    with torch.no_grad():
        for fr in kareler:
            x = torch.from_numpy(fr).permute(2, 0, 1).float().div(255).to(CIHAZ)
            r = model([x])[0]
            keep = (r["labels"] == 1) & (r["scores"] >= 0.7)
            vm.append([rle_kodla(m) for m in (r["masks"][keep, 0] > 0.5).cpu().numpy()])
    hv, wv = kareler[0].shape[:2]
    print(f"kare {len(kareler)}, boyut {wv}x{hv}; kişi maskesi (skor>=0.7) kare başına ort {np.mean([len(v) for v in vm]):.2f}")
    eslesen, toplam_t, belirsiz, ioular, yeni = 0, 0, 0, [], 0
    for t in range(len(vm) - 1):
        A_, B_ = vm[t], vm[t + 1]
        if not B_:
            continue
        M = np.array([[maske_iou_rle(a, b) for a in A_] for b in B_]).reshape(len(B_), len(A_))
        for j in range(len(B_)):
            toplam_t += 1
            adaylar = np.flatnonzero(M[j] > 0.5) if len(A_) else []
            belirsiz += int(len(adaylar) > 1)
            if len(adaylar) >= 1:
                eslesen += 1
                ioular.append(float(M[j].max()))
            else:
                yeni += 1
    print(f"t+1 karesindeki {toplam_t} maskeden {eslesen} tanesi t karesinde IoU>0.5 ile eşleşti ({eslesen / max(toplam_t, 1):.3f}); "
          f"ort. eşleşen IoU {np.mean(ioular):.3f}; birden çok adayı olan {belirsiz}; yeni görünen {yeni}")
    shutil.rmtree(GECICI, ignore_errors=True)
    print(f"\ntoplam süre {time.time() - t_bas:.0f} s; tepe GPU belleği {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
