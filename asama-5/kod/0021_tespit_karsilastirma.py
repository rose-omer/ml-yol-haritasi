"""Ders 0021 — Proje: YOLO26n, RT-DETR-R18 ve D-FINE-nano karşılaştırması.

Tek komut (hazirla çıktısı varsa atlanır; egit her çağrıda yeniden eğitir, toplam ~25 dk; her aşama ayrı da çalışır):
  asama-5\\.venv-gpu\\Scripts\\python.exe -X utf8 araclar\\gpu_calistir.py asama-5\\.venv-gpu\\Scripts\\python.exe asama-5\\kod\\0021_tespit_karsilastirma.py --asama hepsi
Aşamalar: hazirla (veri) | egit (--model yolo26|rtdetr|dfine|yolo26_sizinti) | olc (değerlendirme, gecikme, şekiller) | elle (elle örneğin doğrulaması)

Ders 0014'ün `pycoco` ve `coco_degerlendir` işlevleri içe aktarılır (yeniden yazılmaz).
"""
import argparse
import contextlib
import copy
import importlib
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK / "veri" / "coco"
CALISMA = KOK / "veri" / "0021_video"          # bu dersin geçici dosyaları
sys.path.insert(0, str(KOD))
sys.stdout.reconfigure(encoding="utf-8")
d14 = importlib.import_module("0014_tespit_degerlendirme")

cihaz = "cuda"
KATS = [1, 2, 3, 6, 8]                           # COCO kimlikleri: person, bicycle, car, bus, truck
ADLAR = ["person", "bicycle", "car", "bus", "truck"]
N_KLIP, N_EGIT_KLIP, KARE_UZ, ADIM, BOY = 60, 40, 24, 3, 640   # 24 karelik klip, her 3. kare: 8 kare
EPOCH = 20
BS = 8
TOHUMLAR = (0, 1, 2)
SEC_TOHUM = tuple(int(t) for t in __import__('os').environ.get('TOHUM', '0,1,2').split(','))   # zaman sınırı için aşamayı bölmek
MODELLER = {"yolo26": "YOLO26n", "rtdetr": "RT-DETR-R18", "dfine": "D-FINE-nano"}
HF_ADI = {"rtdetr": "PekingU/rtdetr_r18vd", "dfine": "ustc-community/dfine-nano-coco"}


def baslik(s):
    print(f"\n{'=' * 100}\n{s}\n{'=' * 100}", flush=True)


# ============================================================================ 1. veri
def hazirla():
    baslik("1. Veri: sentetik video klipleri, kare çıkarma, COCO biçimi, sızıntısız ve sızıntılı bölme")
    gt = json.load(open(VERI / "annotations" / "instances_val2017.json", encoding="utf-8"))
    dosyalar = {p.name for p in (VERI / "val2017").iterdir()}
    imgs = sorted([r for r in gt["images"] if r["file_name"] in dosyalar], key=lambda r: r["id"])
    ann = {}
    for a in gt["annotations"]:
        if a["category_id"] in KATS and not a["iscrowd"] and a["bbox"][2] >= 16 and a["bbox"][3] >= 16:
            ann.setdefault(a["image_id"], []).append(a)
    kaynak = [r for r in imgs if len(ann.get(r["id"], [])) >= 2
              and any(a["category_id"] != 1 for a in ann[r["id"]])][:N_KLIP]
    print(f"val2017 yerel alt küme {len(imgs)} görüntü; >=2 kutulu ve >=1 'person dışı' sınıflı: aday sayısı kullanıldı {len(kaynak)}")
    kare_dir = CALISMA / "kareler"
    if CALISMA.exists():
        shutil.rmtree(CALISMA)
    kare_dir.mkdir(parents=True)
    kareler = []
    for c, r in enumerate(kaynak):
        im = Image.open(VERI / "val2017" / r["file_name"]).convert("RGB")
        W, H = im.size
        rng = np.random.default_rng(1000 + c)
        s0 = rng.uniform(0.85, 1.0)
        s1 = s0 - rng.uniform(0.15, 0.30)
        ua, ub, va, vb = rng.uniform(0, 1, 4)
        for k in range(0, KARE_UZ, ADIM):                       # kare çıkarma: her ADIM. kare
            t = k / (KARE_UZ - 1)
            s = s0 + (s1 - s0) * t
            cw, ch = s * W, s * H
            x0 = (W - cw) * (ua + (ub - ua) * t)
            y0 = (H - ch) * (va + (vb - va) * t)
            fr = im.resize((BOY, BOY), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))
            kutular, sinif = [], []
            for a in ann[r["id"]]:
                bx, by, bw, bh = a["bbox"]
                ax1, ay1, ax2, ay2 = bx, by, bx + bw, by + bh
                cx1, cy1, cx2, cy2 = max(ax1, x0), max(ay1, y0), min(ax2, x0 + cw), min(ay2, y0 + ch)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                if (cx2 - cx1) * (cy2 - cy1) < 0.5 * bw * bh:      # yarıdan çoğu kesildiyse at
                    continue
                kb = [(cx1 - x0) * BOY / cw, (cy1 - y0) * BOY / ch, (cx2 - x0) * BOY / cw, (cy2 - y0) * BOY / ch]
                if kb[2] - kb[0] < 4 or kb[3] - kb[1] < 4:
                    continue
                kutular.append(kb); sinif.append(KATS.index(a["category_id"]))
            if not kutular:
                continue
            yol = kare_dir / f"{c:02d}_{k:02d}.jpg"
            fr.save(yol, quality=95)
            kareler.append({"id": c * 100 + k, "clip": c, "k": k, "yol": str(yol), "kutu": kutular, "sinif": sinif})
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(kaynak)).tolist()
    egit_klip = set(perm[:N_EGIT_KLIP])
    temiz = {"egit": [f["id"] for f in kareler if f["clip"] in egit_klip],
             "val": [f["id"] for f in kareler if f["clip"] not in egit_klip]}
    n_val = len(temiz["val"])
    idx = rng.permutation(len(kareler)).tolist()                    # sızıntılı: kare düzeyinde rastgele, aynı val boyu
    sizinti = {"val": sorted(kareler[i]["id"] for i in idx[:n_val]), "egit": sorted(kareler[i]["id"] for i in idx[n_val:])}
    json.dump({"kareler": kareler, "temiz": temiz, "sizinti": sizinti}, open(CALISMA / "meta.json", "w"))
    print(f"klip {len(kaynak)}, kare {len(kareler)} (klip başına <= {KARE_UZ // ADIM}); kutu {sum(len(f['kutu']) for f in kareler)}")
    byk = {f["id"]: f for f in kareler}
    for ad, b in (("temiz (klip düzeyinde)", temiz), ("sızıntılı (kare düzeyinde)", sizinti)):
        ce = {byk[i]["clip"] for i in b["egit"]}; cv = {byk[i]["clip"] for i in b["val"]}
        print(f"bölme {ad}: eğitim {len(b['egit'])} kare / {len(ce)} klip, doğrulama {len(b['val'])} kare / {len(cv)} klip; ortak klip {len(ce & cv)}")
    for ad in ADLAR:
        n = sum(f["sinif"].count(ADLAR.index(ad)) for f in kareler)
        print(f"  sınıf {ad}: {n} kutu")
    # sızıntı ölçüsü: 32x32 gri küçük resim, ortalaması çıkarılmış ve birim normlu; en yakın eğitim karesine uzaklık
    th = {}
    for f in kareler:
        v = np.asarray(Image.open(f["yol"]).convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
        v = v - v.mean(); th[f["id"]] = v / (np.linalg.norm(v) + 1e-9)

    def en_yakin(b):
        E = np.stack([th[i] for i in b["egit"]]); eid = b["egit"]
        d, ayni = [], 0
        for i in b["val"]:
            dd = np.linalg.norm(E - th[i], axis=1); j = int(dd.argmin())
            d.append(dd[j]); ayni += byk[eid[j]]["clip"] == byk[i]["clip"]
        return np.array(d), ayni / len(b["val"])
    dT, aT = en_yakin(temiz); dS, aS = en_yakin(sizinti)
    print(f"en yakın eğitim karesine uzaklık (32x32 gri, 0..2): temiz bölme ortanca {np.median(dT):.3f}, "
          f"sızıntılı bölme ortanca {np.median(dS):.3f}; en yakın eğitim karesi aynı klipten olan doğrulama oranı: temiz {aT:.2f}, sızıntılı {aS:.2f}")
    p_yok = (1 - len(sizinti["egit"]) / len(kareler)) ** 7
    print(f"elle beklenti: bir doğrulama karesinin 7 kardeşinden hiçbiri eğitimde olmama olasılığı = (1 - {len(sizinti['egit'])}/{len(kareler)})^7 = {p_yok:.5f}")
    np.save(CALISMA / "sizinti_mesafe.npy", np.stack([np.pad(dT, (0, max(0, len(dS) - len(dT)))), np.pad(dS, (0, max(0, len(dT) - len(dS))))]))
    # YOLO dizinleri (resim/etiket) ve COCO JSON
    for ad, b in (("yolo", temiz), ("yolo_sizinti", sizinti)):
        for bol in ("egit", "val"):
            (CALISMA / ad / "images" / bol).mkdir(parents=True); (CALISMA / ad / "labels" / bol).mkdir(parents=True)
            for i in b[bol]:
                f = byk[i]; kd = Path(f["yol"]).name
                shutil.copy(f["yol"], CALISMA / ad / "images" / bol / kd)
                with open(CALISMA / ad / "labels" / bol / (Path(kd).stem + ".txt"), "w") as fh:
                    for kb, sc in zip(f["kutu"], f["sinif"]):
                        fh.write(f"{sc} {(kb[0] + kb[2]) / 2 / BOY:.6f} {(kb[1] + kb[3]) / 2 / BOY:.6f} {(kb[2] - kb[0]) / BOY:.6f} {(kb[3] - kb[1]) / BOY:.6f}\n")
        (CALISMA / f"{ad}.yaml").write_text(
            f"path: {(CALISMA / ad).as_posix()}\ntrain: images/egit\nval: images/val\nnames:\n" + "".join(f"  {i}: {a}\n" for i, a in enumerate(ADLAR)))
    for ad, b in (("temiz", temiz), ("sizinti", sizinti)):
        for bol in ("egit", "val"):
            json.dump(coco_gt(byk, b[bol]), open(CALISMA / f"coco_{ad}_{bol}.json", "w"))
    print(f"COCO JSON (kategori kimlikleri COCO'daki {KATS}; alan = genişlik*yükseklik): {CALISMA / 'coco_temiz_val.json'}")


def coco_gt(byk, idler):
    ims, an = [], []
    for i in idler:
        f = byk[i]
        ims.append({"id": i, "file_name": Path(f["yol"]).name, "width": BOY, "height": BOY})
        for kb, sc in zip(f["kutu"], f["sinif"]):
            w, h = kb[2] - kb[0], kb[3] - kb[1]
            an.append({"id": len(an) + 1, "image_id": i, "category_id": KATS[sc], "bbox": [kb[0], kb[1], w, h],
                       "area": w * h, "iscrowd": 0})
    return {"images": ims, "annotations": an, "categories": [{"id": k, "name": a} for k, a in zip(KATS, ADLAR)]}


def meta():
    m = json.load(open(CALISMA / "meta.json"))
    return {f["id"]: f for f in m["kareler"]}, m


# ============================================================================ 2. eğitim
def tensor_yukle(f):
    return torch.from_numpy(np.asarray(Image.open(f["yol"]).convert("RGB")).copy()).permute(2, 0, 1)


def egit_hf(tur, seed, idler, byk, hedef):
    from transformers import DFineForObjectDetection, RTDetrForObjectDetection
    cls = RTDetrForObjectDetection if tur == "rtdetr" else DFineForObjectDetection
    torch.manual_seed(seed); np.random.seed(seed)
    m = cls.from_pretrained(HF_ADI[tur], num_labels=len(KATS), ignore_mismatched_sizes=True)
    if hasattr(m.config, "anchor_image_size"):
        m.config.anchor_image_size = None
    m.to(cihaz).train()
    X = torch.stack([tensor_yukle(byk[i]) for i in idler])
    Y = [(torch.tensor(byk[i]["sinif"]), torch.tensor(byk[i]["kutu"], dtype=torch.float32) / BOY) for i in idler]
    bb = [p for n, p in m.named_parameters() if "backbone" in n]
    dg = [p for n, p in m.named_parameters() if "backbone" not in n]
    lr = 2e-4
    opt = torch.optim.AdamW([{"params": dg, "lr": lr}, {"params": bb, "lr": lr * 0.1}], weight_decay=1e-4)
    n = len(idler); adim = (n + BS - 1) // BS; toplam = adim * EPOCH; isinma = 30
    g = torch.Generator().manual_seed(seed)
    t0 = time.time(); kay = []; st = 0
    for ep in range(EPOCH):
        perm = torch.randperm(n, generator=g).tolist(); es = []
        for s in range(0, n, BS):
            ii = perm[s:s + BS]
            x = X[ii].to(cihaz).float() / 255
            etik = []
            flip = torch.rand(len(ii), generator=g) < 0.5
            for j, q in enumerate(ii):
                c, b = Y[q]
                cx, cy, w, h = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
                if flip[j]:
                    x[j] = x[j].flip(-1); cx = 1 - cx
                etik.append({"class_labels": c.to(cihaz), "boxes": torch.stack([cx, cy, w, h], -1).to(cihaz)})
            f = min(1.0, (st + 1) / isinma) * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * st / toplam)))
            for gr, base in zip(opt.param_groups, (lr, lr * 0.1)):
                gr["lr"] = base * f
            kayip = m(pixel_values=x, labels=etik).loss
            opt.zero_grad(set_to_none=True); kayip.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.1); opt.step()
            es.append(kayip.item()); st += 1
        kay.append(float(np.mean(es)))
    sure = time.time() - t0
    hedef.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(hedef)
    json.dump({"sure": sure, "kayip": kay}, open(hedef / "egitim.json", "w"))
    print(f"{MODELLER[tur]} tohum {seed}: {EPOCH} epoch x {adim} adım = {toplam} adım, süre {sure:.0f} sn, kayıp ilk/son epoch {kay[0]:.3f} / {kay[-1]:.3f}", flush=True)
    del m, opt; torch.cuda.empty_cache()


def egit_yolo(seed, ad_veri, ad_calisma):
    import logging
    from ultralytics import YOLO
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    y = YOLO(str(KOK / "agirlik" / "ultralytics" / "yolo26n.pt"))
    t0 = time.time()
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon), contextlib.redirect_stderr(tampon):
        y.train(data=str(CALISMA / f"{ad_veri}.yaml"), epochs=EPOCH, imgsz=BOY, batch=BS, seed=seed, deterministic=False,
                workers=0, device=0, optimizer="AdamW", lr0=1e-3, lrf=0.01, cos_lr=True, warmup_epochs=1, weight_decay=1e-4,
                mosaic=0, mixup=0, hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=0, scale=0, shear=0, perspective=0,
                flipud=0, fliplr=0.5, erasing=0, close_mosaic=0, val=False, plots=False, amp=False, verbose=False,
                project=str(CALISMA / "yolo_kosu"), name=ad_calisma, exist_ok=True)
    sure = time.time() - t0
    (CALISMA / "yolo_kosu").mkdir(exist_ok=True)
    (CALISMA / "yolo_kosu" / f"{ad_calisma}.log").write_text(tampon.getvalue(), encoding="utf-8")
    print(f"YOLO26n ({ad_veri}) tohum {seed}: {EPOCH} epoch, süre {sure:.0f} sn", flush=True)
    del y; torch.cuda.empty_cache()


def egit(model):
    byk, m = meta()
    baslik(f"2. İnce ayar: {model}  ({EPOCH} epoch, yığın {BS}, 640x640, yalnız yatay çevirme, tohumlar {TOHUMLAR})")
    if model == "yolo26":
        for s in TOHUMLAR:
            egit_yolo(s, "yolo", f"y26_s{s}")
    elif model == "yolo26_sizinti":
        egit_yolo(0, "yolo_sizinti", "y26_sizinti_s0")
    else:
        for s in SEC_TOHUM:
            egit_hf(model, s, m["temiz"]["egit"], byk, CALISMA / "ckpt" / f"{model}_s{s}")


# ============================================================================ 3. çıkarım sarmalayıcıları
CONF = 0.001


class Yolo26:
    def __init__(self, agirlik, nms=None):
        from ultralytics import YOLO
        self.m = YOLO(str(agirlik)).model.to(cihaz).float().eval()
        self.bas = self.m.model[-1]
        self.nms = nms                          # None: NMS'siz uçtan uca; sayı: güven eşiği ile NMS (bir-çok dalı)

    def to(self, dt):
        self.m.to(dt); return self

    def ileri(self, x):
        self.bas.end2end = self.nms is None
        o = self.m(x)
        return o[0] if isinstance(o, (tuple, list)) else o

    def sonisle(self, o):
        if self.nms is None:
            sonuc = []
            for r in o:
                r = r.float(); k = r[:, 4] > CONF
                sonuc.append((r[k, :4], r[k, 4], r[k, 5].long()))
            return sonuc
        from ultralytics.utils.nms import non_max_suppression
        return [(r[:, :4].float(), r[:, 4].float(), r[:, 5].long()) for r in non_max_suppression(o.float(), self.nms, 0.7, max_det=300)]


class Detr:
    def __init__(self, tur, yol):
        from transformers import DFineForObjectDetection, RTDetrForObjectDetection
        cls = RTDetrForObjectDetection if tur == "rtdetr" else DFineForObjectDetection
        self.m = cls.from_pretrained(str(yol)).to(cihaz).float().eval()
        if hasattr(self.m.config, "anchor_image_size"):
            self.m.config.anchor_image_size = None
        self.nms = None

    def to(self, dt):
        self.m.to(dt); return self

    def ileri(self, x):
        return self.m(pixel_values=x)

    def sonisle(self, o):
        lg = o.logits.float(); bx = o.pred_boxes.float()
        C = lg.shape[-1]
        s, idx = lg.sigmoid().flatten(1).topk(300, dim=1)
        q, c = idx // C, idx % C
        sonuc = []
        for j in range(lg.shape[0]):
            b = bx[j][q[j]]
            xy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], -1) * BOY
            k = s[j] > CONF
            sonuc.append((xy[k], s[j][k], c[j][k]))
        return sonuc


def yukle_model(ad, tohum=0, nms=None):
    if ad == "yolo26":
        return Yolo26(CALISMA / "yolo_kosu" / f"y26_s{tohum}" / "weights" / "last.pt", nms)
    return Detr(ad, CALISMA / "ckpt" / f"{ad}_s{tohum}")


@torch.inference_mode()
def tahmin(model, idler, byk, dt, bs=16):
    """Dönüş: kare kimliği -> (kutu xyxy np, skor np, sınıf np)."""
    sonuc = {}
    for s in range(0, len(idler), bs):
        ii = idler[s:s + bs]
        x = torch.stack([tensor_yukle(byk[i]) for i in ii]).to(cihaz).to(dt) / 255
        for i, (b, sc, c) in zip(ii, model.sonisle(model.ileri(x))):
            sonuc[i] = (b.float().cpu().numpy(), sc.float().cpu().numpy(), c.cpu().numpy())
    return sonuc


def coco_liste(tah):
    out = []
    for i, (b, s, c) in tah.items():
        for bb, ss, cc in zip(b.tolist(), s.tolist(), c.tolist()):
            out.append({"image_id": i, "category_id": KATS[cc], "score": ss, "bbox": [bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]]})
    return out


def ap_ozet(gt, tah):
    e = d14.pycoco(gt, coco_liste(tah))
    return e.stats[:6] * 100          # AP, AP50, AP75, APs, APm, APl


# ============================================================================ 4. hata analizi
def hata_analizi(tah, byk, idler, esik=0.3):
    """Güven >= esik tespitleri: TP, FP türleri (sınıf karışıklığı, konumlama, yinelenen, arka plan), FN (boyuta göre)."""
    tp = fp_sinif = fp_konum = fp_yin = fp_arka = 0
    fn = {"small": 0, "medium": 0, "large": 0}
    gtn = {"small": 0, "medium": 0, "large": 0}
    kacan = {}
    for i in idler:
        f = byk[i]
        G = torch.tensor(f["kutu"]); gc = np.array(f["sinif"])
        b, s, c = tah[i]
        k = s >= esik; b, s, c = b[k], s[k], c[k]
        eslesen = np.zeros(len(G), bool)
        iou = box_iou(torch.tensor(b), G).numpy() if len(b) else np.zeros((0, len(G)))
        for j in np.argsort(-s):
            ayni = np.where((gc == c[j]) & ~eslesen & (iou[j] >= 0.5))[0]
            if len(ayni):
                g = ayni[iou[j][ayni].argmax()]; eslesen[g] = True; tp += 1
            elif len(G) and ((gc == c[j]) & (iou[j] >= 0.5)).any():
                fp_yin += 1
            elif len(G) and ((gc != c[j]) & (iou[j] >= 0.5)).any():
                fp_sinif += 1
            elif len(G) and ((gc == c[j]) & (iou[j] >= 0.1)).any():
                fp_konum += 1
            else:
                fp_arka += 1
        for g in range(len(G)):
            a = (G[g, 2] - G[g, 0]).item() * (G[g, 3] - G[g, 1]).item()
            boy = "small" if a < 32 ** 2 else ("medium" if a < 96 ** 2 else "large")
            gtn[boy] += 1
            if not eslesen[g]:
                fn[boy] += 1; kacan[i] = kacan.get(i, 0) + 1
    return dict(tp=tp, fp_sinif=fp_sinif, fp_konum=fp_konum, fp_yin=fp_yin, fp_arka=fp_arka, fn=fn, gtn=gtn, kacan=kacan)


# ============================================================================ 5. ölçüm
def gpu_sessiz(bekle=60):
    t = time.time()
    while True:
        u = int(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip().splitlines()[0])
        if u < 15 or time.time() - t > bekle:
            print(f"GPU kullanımı (ölçüm öncesi, nvidia-smi): %{u}; {time.time() - t:.0f} sn beklendi"); return
        time.sleep(5)


def sync():
    torch.cuda.synchronize()


@torch.inference_mode()
def gecikme(varyantlar, dizi, tur=300, isinma=30):
    """varyantlar: ad -> (model, dtype). Her tur her varyant bir kare işler (dönüşümlü: paylaşımlı GPU'da çekişme eşit dağılır).
    Aşamalar: ön işleme (uint8 NumPy -> GPU float), ağ, son işleme (+ CPU'ya kopya). Dönüş: ad -> dict(pre, ag, son, top)."""
    def bir(model, dt, a):
        sync(); t0 = time.perf_counter()
        x = torch.from_numpy(a).to(cihaz).permute(2, 0, 1)[None].to(dt) / 255
        sync(); t1 = time.perf_counter()
        o = model.ileri(x)
        sync(); t2 = time.perf_counter()
        r = model.sonisle(o)
        _ = [t.cpu() for t in r[0]]
        sync(); t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3
    for j in range(isinma):
        for m, dt in varyantlar.values():
            bir(m, dt, dizi[j % len(dizi)])
    olc = {k: [] for k in varyantlar}
    for j in range(tur):
        for k, (m, dt) in varyantlar.items():
            olc[k].append(bir(m, dt, dizi[(j + 7) % len(dizi)]))
    return {k: np.array(v) for k, v in olc.items()}


def tepe_bellek(model, dt, a, n=10):
    gc_ = __import__("gc"); gc_.collect(); torch.cuda.empty_cache()
    agirlik = sum(p.numel() * p.element_size() for p in (model.m.parameters())) / 2 ** 20
    onceki = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(n):
            x = torch.from_numpy(a).to(cihaz).permute(2, 0, 1)[None].to(dt) / 255
            r = model.sonisle(model.ileri(x)); _ = [t.cpu() for t in r[0]]
    sync()
    return agirlik, (torch.cuda.max_memory_allocated() - onceki) / 2 ** 20


def olc():
    byk, m = meta()
    gt_val = json.load(open(CALISMA / "coco_temiz_val.json"))
    val = m["temiz"]["val"]
    ADS = list(MODELLER)
    baslik("3. Doğruluk: mAP@0.5:0.95 (pycocotools), 3 tohum, FP32 ve FP16")
    print(f"doğrulama: {len(val)} kare, {len({byk[i]['clip'] for i in val})} klip, {len(gt_val['annotations'])} kutu; "
          f"eğitim {len(m['temiz']['egit'])} kare; GT alan eşikleri COCO ile aynı (32^2, 96^2) ve alan = w*h")
    print("eğitim süreleri (sn), son epoch eğitim kaybı:")
    for ad in ADS:
        for s in TOHUMLAR:
            if ad == "yolo26":
                import csv
                sat = list(csv.DictReader(open(CALISMA / "yolo_kosu" / f"y26_s{s}" / "results.csv")))[-1]
                sat = {k.strip(): v for k, v in sat.items()}
                print(f"  {MODELLER[ad]} tohum {s}: süre {float(sat['time']):.0f} sn, epoch {sat['epoch']}, kutu kaybı {float(sat['train/box_loss']):.3f}")
            else:
                yol = CALISMA / "ckpt" / f"{ad}_s{s}" / "egitim.json"
                if yol.exists():
                    e = json.load(open(yol))
                    print(f"  {MODELLER[ad]} tohum {s}: süre {e['sure']:.0f} sn, kayıp ilk/son epoch {e['kayip'][0]:.3f} / {e['kayip'][-1]:.3f}")
    sonuc = {}      # (ad, dt) -> (tohum, 6) dizi
    tah0 = {}
    for ad in ADS:
        for dtn, dt in (("FP32", torch.float32), ("FP16", torch.float16)):
            satir = []
            for s in TOHUMLAR:
                mod = yukle_model(ad, s).to(dt)
                tah = tahmin(mod, val, byk, dt)
                if s == 0 and dtn == "FP32":
                    tah0[ad] = tah
                satir.append(ap_ozet(gt_val, tah)); del mod
                torch.cuda.empty_cache()
            sonuc[(ad, dtn)] = np.array(satir)
    print("\nmodel | duyarlılık | AP ort ± std (tohum 0,1,2) | AP50 | AP75 | APs | APm | APl | tohum başına AP")
    for (ad, dtn), a in sonuc.items():
        mu, sd = a.mean(0), a.std(0, ddof=1)
        print(f"{MODELLER[ad]} | {dtn} | {mu[0]:.2f} ± {sd[0]:.2f} | {mu[1]:.2f} ± {sd[1]:.2f} | {mu[2]:.2f} ± {sd[2]:.2f} | "
              f"{mu[3]:.2f} | {mu[4]:.2f} | {mu[5]:.2f} | " + ", ".join(f"{v:.2f}" for v in a[:, 0]))
    print("FP16 - FP32 AP farkı (tohum ortalaması): " + "; ".join(
        f"{MODELLER[ad]} {sonuc[(ad, 'FP16')][:, 0].mean() - sonuc[(ad, 'FP32')][:, 0].mean():+.2f}" for ad in ADS))

    # Ders 0014 değerlendiricisi ile çapraz kontrol (tohum 0, FP32)
    print("\nÇapraz kontrol: Ders 0014 coco_degerlendir ile pycocotools (tohum 0, FP32), 12 istatistiğin en büyük mutlak farkı")
    for ad in ADS:
        r = d14.coco_degerlendir(gt_val, coco_liste(tah0[ad]))["stats"]
        e = d14.pycoco(gt_val, coco_liste(tah0[ad])).stats
        print(f"  {MODELLER[ad]}: AP kendi {r[0] * 100:.4f}, pycocotools {e[0] * 100:.4f}; en büyük fark {np.abs(r - e).max():.2e}")

    # klip düzeyinde bootstrap (100 yeniden örnekleme): doğrulama kümesi örnekleme belirsizliği
    baslik("4. Klip düzeyinde bootstrap (doğrulama klipleri yerine koyarak çekilir; tohum 0, FP32)")
    klipler = sorted({byk[i]["clip"] for i in val})
    kare_klip = {c: [i for i in val if byk[i]["clip"] == c] for c in klipler}
    rng = np.random.default_rng(0)
    B = 100
    bs_ap = {ad: [] for ad in ADS}
    dets = {ad: coco_liste(tah0[ad]) for ad in ADS}
    gt_im = {im["id"]: im for im in gt_val["images"]}
    gt_an = {}
    for a in gt_val["annotations"]:
        gt_an.setdefault(a["image_id"], []).append(a)
    for _ in range(B):
        cek = rng.choice(klipler, len(klipler), replace=True)
        yeni, eski = [], {}
        for r, c in enumerate(cek):
            for i in kare_klip[c]:
                nid = r * 100000 + i; yeni.append(nid); eski.setdefault(i, []).append(nid)
        g = {"images": [dict(gt_im[i], id=n) for i in eski for n in eski[i]], "categories": gt_val["categories"],
             "annotations": [dict(a, image_id=n, id=len(gt_val["annotations"]) + n * 10 + k) for i in eski for n in eski[i] for k, a in enumerate(gt_an.get(i, []))]}
        for ad in ADS:
            d = [dict(x, image_id=n) for x in dets[ad] if x["image_id"] in eski for n in eski[x["image_id"]]]
            bs_ap[ad].append(d14.pycoco(g, d).stats[0] * 100)
    for ad in ADS:
        v = np.array(bs_ap[ad]); print(f"  {MODELLER[ad]}: AP ortalaması {v.mean():.2f}, std {v.std(ddof=1):.2f}, %95 aralık [{np.percentile(v, 2.5):.2f}; {np.percentile(v, 97.5):.2f}]")
    for a1, a2 in (("dfine", "rtdetr"), ("yolo26", "rtdetr"), ("yolo26", "dfine")):
        d = np.array(bs_ap[a1]) - np.array(bs_ap[a2])
        print(f"  fark {MODELLER[a1]} - {MODELLER[a2]}: ortalama {d.mean():+.2f}, %95 aralık [{np.percentile(d, 2.5):+.2f}; {np.percentile(d, 97.5):+.2f}], farkın pozitif olduğu örnekleme oranı {np.mean(d > 0):.2f}")

    # hata analizi
    baslik("5. Hata analizi (tohum 0, FP32, güven >= 0,3, IoU eşiği 0,5)")
    ha = {ad: hata_analizi(tah0[ad], byk, val) for ad in ADS}
    print("model | TP | FP toplam (sınıf karışıklığı / konumlama / yinelenen / arka plan) | FN (küçük / orta / büyük) | duyarlılık | anma")
    for ad in ADS:
        h = ha[ad]; fp = h["fp_sinif"] + h["fp_konum"] + h["fp_yin"] + h["fp_arka"]; fn = sum(h["fn"].values())
        print(f"{MODELLER[ad]} | {h['tp']} | {fp} ({h['fp_sinif']} / {h['fp_konum']} / {h['fp_yin']} / {h['fp_arka']}) | "
              f"{fn} ({h['fn']['small']} / {h['fn']['medium']} / {h['fn']['large']}) | {h['tp'] / max(1, h['tp'] + fp):.3f} | {h['tp'] / max(1, h['tp'] + fn):.3f}")
    g = ha[ADS[0]]["gtn"]
    print(f"GT kutu sayısı: küçük {g['small']}, orta {g['medium']}, büyük {g['large']}")
    # üç modelin birlikte kaçırdığı kutular
    print("üç modelin de kaçırdığı kare sayısı (en az bir kaçan kutu): " + str(len(set.intersection(*[set(ha[ad]['kacan']) for ad in ADS]))))

    # gecikme
    baslik("6. Gecikme: batch 1, 640x640, ısınma 30, tur 300, her aşamada cuda.synchronize (ön işleme + ağ + son işleme + CPU'ya kopya)")
    gpu_sessiz()
    dizi = [np.asarray(Image.open(byk[i]["yol"]).convert("RGB")).copy() for i in val[:40]]
    ms = {ad: yukle_model(ad, 0) for ad in ADS}
    y_n1 = yukle_model("yolo26", 0, nms=CONF); y_n2 = yukle_model("yolo26", 0, nms=0.25)
    var32 = {"YOLO26n (NMS'siz)": (ms["yolo26"], torch.float32), "YOLO26n + NMS (güven 0,001)": (y_n1, torch.float32),
             "YOLO26n + NMS (güven 0,25)": (y_n2, torch.float32), "RT-DETR-R18": (ms["rtdetr"], torch.float32), "D-FINE-nano": (ms["dfine"], torch.float32)}
    r32 = gecikme(var32, dizi)
    for mm in (ms["yolo26"], y_n1, y_n2, ms["rtdetr"], ms["dfine"]):
        mm.to(torch.float16)
    var16 = {k + " FP16": (mm, torch.float16) for k, (mm, _) in var32.items()}
    r16 = gecikme(var16, dizi)
    for mm in (ms["yolo26"], y_n1, y_n2, ms["rtdetr"], ms["dfine"]):
        mm.to(torch.float32)
    rr = {**r32, **r16}
    print("\nvaryant | ön ms | ağ ms | son ms | toplam ortanca | p90 | p99 | en küçük | FPS (1000/ortanca) | FPS (1000/en küçük)")
    for k, v in rr.items():
        t = v[:, 3]
        print(f"{k} | {np.median(v[:, 0]):.2f} | {np.median(v[:, 1]):.2f} | {np.median(v[:, 2]):.2f} | {np.median(t):.2f} | {np.percentile(t, 90):.2f} | "
              f"{np.percentile(t, 99):.2f} | {t.min():.2f} | {1000 / np.median(t):.1f} | {1000 / t.min():.1f}")
    # NMS'siz YOLO26n son işleme maliyeti ile NMS'li YOLO26n karşılaştırması (aynı ağırlık, bir-çok dalı)
    print("\nYOLO26n'in son işleme süresi (ortanca ms): NMS'siz %.2f; NMS güven 0,001: %.2f; NMS güven 0,25: %.2f" % tuple(
        np.median(r32[k][:, 2]) for k in ("YOLO26n (NMS'siz)", "YOLO26n + NMS (güven 0,001)", "YOLO26n + NMS (güven 0,25)")))
    # NMS'li yoldan AP (bir-çok dalı + NMS 0,7, güven 0,001)
    modn = yukle_model("yolo26", 0, nms=CONF)
    apn = ap_ozet(gt_val, tahmin(modn, val, byk, torch.float32))
    print(f"YOLO26n bir-çok dalı + NMS (güven 0,001, IoU 0,7) AP (tohum 0): {apn[0]:.2f}; NMS'siz uçtan uca yol: {sonuc[('yolo26', 'FP32')][0, 0]:.2f}")
    del modn
    # bellek
    print("\nmodel | duyarlılık | ağırlık MB | etkinleştirme tepe MB (torch.cuda.max_memory_allocated farkı) | parametre M")
    bel = {}
    for ad in ADS:
        for dtn, dt in (("FP32", torch.float32), ("FP16", torch.float16)):
            ms[ad].to(dt); w, p = tepe_bellek(ms[ad], dt, dizi[0]); ms[ad].to(torch.float32)
            bel[(ad, dtn)] = (w, p)
            print(f"{MODELLER[ad]} | {dtn} | {w:.1f} | {p:.1f} | {sum(q.numel() for q in ms[ad].m.parameters()) / 1e6:.2f}")

    # sızıntı deneyi
    baslik("7. Sızıntı deneyi: YOLO26n, tohum 0; sızıntılı (kare düzeyinde) bölme ile sızıntısız (klip düzeyinde) bölme")
    gsz = json.load(open(CALISMA / "coco_sizinti_val.json"))
    modl = Yolo26(CALISMA / "yolo_kosu" / "y26_sizinti_s0" / "weights" / "last.pt")
    apl = ap_ozet(gsz, tahmin(modl, m["sizinti"]["val"], byk, torch.float32))
    apc = sonuc[("yolo26", "FP32")][0]
    print(f"sızıntılı bölme: eğitim {len(m['sizinti']['egit'])}, doğrulama {len(m['sizinti']['val'])} kare, AP {apl[0]:.2f}, AP50 {apl[1]:.2f}")
    print(f"temiz bölme    : eğitim {len(m['temiz']['egit'])}, doğrulama {len(m['temiz']['val'])} kare, AP {apc[0]:.2f}, AP50 {apc[1]:.2f}")
    print(f"şişme (sızıntılı - temiz): AP {apl[0] - apc[0]:+.2f}, AP50 {apl[1] - apc[1]:+.2f}  (tek tohum; doğrulama kümeleri farklı: tam eşdeğer karşılaştırma değil)")

    # şekiller
    sekil(byk, val, ADS, sonuc, rr, tah0, ha)
    # SVG için özet
    json.dump({"ap": {f"{a}_{d}": v.tolist() for (a, d), v in sonuc.items()}}, open(CALISMA / "ozet.json", "w"))


def sekil(byk, val, ADS, sonuc, rr, tah0, ha):
    mesafe = np.load(CALISMA / "sizinti_mesafe.npy")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(mesafe[0][mesafe[0] > 0], bins=20, alpha=.7, label="klip düzeyinde bölme"); ax[0].hist(mesafe[1][mesafe[1] > 0], bins=20, alpha=.7, label="kare düzeyinde bölme")
    ax[0].set_xlabel("en yakın eğitim karesine uzaklık (32x32 gri)"); ax[0].set_ylabel("doğrulama karesi"); ax[0].set_title("Sızıntı: yakın kopyalar"); ax[0].legend()
    renk = {"yolo26": "C0", "rtdetr": "C1", "dfine": "C2"}
    for j, ad in enumerate(ADS):
        a = sonuc[(ad, "FP32")][:, 0]
        ax[1].bar(j, a.mean(), yerr=a.std(ddof=1), color=renk[ad], capsize=4); ax[1].scatter([j] * len(a), a, c="k", s=12, zorder=3)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels([MODELLER[a] for a in ADS]); ax[1].set_ylabel("AP@[.5:.95]"); ax[1].set_title("3 tohum: ortalama ± std")
    for k, v in rr.items():
        if "FP16" in k:
            continue
        ad = "yolo26" if k.startswith("YOLO") else ("rtdetr" if k.startswith("RT") else "dfine")
        ap = sonuc[(ad, "FP32")][:, 0].mean()
        ax[2].scatter(np.median(v[:, 3]), ap, s=70, c=renk[ad], marker="o" if "NMS'siz" in k or ad != "yolo26" else "s")
        ax[2].annotate(k, (np.median(v[:, 3]), ap), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax[2].set_xlabel("uçtan uca ortanca gecikme, ms (batch 1, FP32)"); ax[2].set_ylabel("AP"); ax[2].set_title("Doğruluk - gecikme")
    fig.tight_layout(); fig.savefig(CIKTI / "0021_karsilastirma.png", dpi=110); plt.close(fig)
    # gecikme dağılımı
    fig, ax = plt.subplots(figsize=(8, 4))
    ks = [k for k in rr if "FP16" not in k]
    ax.boxplot([rr[k][:, 3] for k in ks], vert=False, showfliers=True, flierprops=dict(markersize=2))
    ax.set_yticks(range(1, len(ks) + 1)); ax.set_yticklabels(ks, fontsize=8); ax.set_xlabel("ms"); ax.set_title("Uçtan uca gecikme dağılımı (FP32, batch 1, 300 tur)")
    fig.tight_layout(); fig.savefig(CIKTI / "0021_gecikme_dagilimi.png", dpi=110); plt.close(fig)
    # hata örnekleri: en çok kaçan kutulu 4 kare (üç modelin toplamı)
    skor = {i: sum(ha[ad]["kacan"].get(i, 0) for ad in ADS) for i in val}
    sec = sorted(val, key=lambda i: -skor[i])[:3]
    fig, ax = plt.subplots(len(sec), 3, figsize=(12, 4 * len(sec)))
    for r, i in enumerate(sec):
        f = byk[i]; im = Image.open(f["yol"])
        for c, ad in enumerate(ADS):
            a = ax[r, c]; a.imshow(im); a.axis("off")
            for kb, sc in zip(f["kutu"], f["sinif"]):
                a.add_patch(plt.Rectangle((kb[0], kb[1]), kb[2] - kb[0], kb[3] - kb[1], fill=False, ec="lime", lw=1.5, ls="--"))
            b, s, cl = tah0[ad][i]
            for bb, ss, cc in zip(b, s, cl):
                if ss >= 0.3:
                    a.add_patch(plt.Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, ec="red", lw=1.5))
                    a.text(bb[0], bb[1], f"{ADLAR[cc]} {ss:.2f}", color="yellow", fontsize=7, va="bottom", bbox=dict(fc="black", alpha=.5, pad=0.5))
            a.set_title(f"{MODELLER[ad]} — kare {f['clip']:02d}_{f['k']:02d}", fontsize=9)
    fig.suptitle("Yeşil kesik: gerçek kutu; kırmızı: tespit (güven >= 0,3)", y=0.995)
    fig.tight_layout(); fig.savefig(CIKTI / "0021_hata_ornekleri.png", dpi=80); plt.close(fig)
    print("\nşekiller: " + ", ".join(str(CIKTI / n) for n in ("0021_karsilastirma.png", "0021_gecikme_dagilimi.png", "0021_hata_ornekleri.png")))


# ============================================================================ 8. elle örnek doğrulaması
def elle():
    baslik("8. Elle örneğin doğrulaması (derste kâğıtla yapılan hesaplar)")
    # (a) COCO kutusunu kırpılmış kareye taşıma: görüntü 640x480, kırpma x0=20, y0=10, cw=576, ch=432 (s=0,9)
    bx, by, bw, bh = 100, 50, 200, 100
    x0, y0, cw, ch = 20, 10, 576, 432
    kb = [(max(bx, x0) - x0) * BOY / cw, (max(by, y0) - y0) * BOY / ch,
          (min(bx + bw, x0 + cw) - x0) * BOY / cw, (min(by + bh, y0 + ch) - y0) * BOY / ch]
    w, h = kb[2] - kb[0], kb[3] - kb[1]
    print(f"(a) kutu xyxy {[round(v, 3) for v in kb]}, w {w:.3f}, h {h:.3f}, alan {w * h:.1f}; küçük<{32 ** 2}, orta<{96 ** 2}")
    # (b) bölme sızıntısı olasılığı
    print(f"(b) 305/449 = {305 / 449:.4f}; 1 - 305/449 = {1 - 305 / 449:.4f}; ln = {np.log(1 - 305 / 449):.4f}; x7 = {7 * np.log(1 - 305 / 449):.3f}; exp = {(1 - 305 / 449) ** 7:.5f}")
    # (c) tohum ortalaması ve örnek standart sapması (ddof=1), derste elle yapılır
    oz = json.load(open(CALISMA / "ozet.json"))["ap"]
    for ad in MODELLER:
        a = np.array(oz[f"{ad}_FP32"])[:, 0]
        d = a - a.mean()
        print(f"(c) {MODELLER[ad]}: AP {', '.join(f'{v:.2f}' for v in a)}; toplam {a.sum():.2f}; ortalama {a.mean():.4f}; sapmalar {', '.join(f'{v:.4f}' for v in d)}; "
              f"kareler toplamı {np.sum(d ** 2):.4f}; /(n-1) {np.sum(d ** 2) / 2:.4f}; kök {np.sqrt(np.sum(d ** 2) / 2):.4f}")
    # (d) hata analizi: kesinlik ve anma (Bölüm 5 çıktısındaki sayılar)
    for ad, tp, fp, fn in (("YOLO26n", 229, 62, 440), ("RT-DETR-R18", 491, 313, 178), ("D-FINE-nano", 527, 491, 142)):
        print(f"(d) {ad}: TP+FN = {tp + fn}; kesinlik {tp}/{tp + fp} = {tp / (tp + fp):.4f}; anma {tp}/{tp + fn} = {tp / (tp + fn):.4f}; F1 = {2 * tp / (2 * tp + fp + fn):.4f}")
    # (e) FPS = 1000 / ortanca gecikme (Bölüm 6 çıktısındaki ortancalar)
    for ad, ms in (("YOLO26n NMS'siz", 16.74), ("RT-DETR-R18", 20.32), ("D-FINE-nano", 31.17)):
        print(f"(e) {ad}: 1000/{ms} = {1000 / ms:.2f} FPS")
    # (g) tohum ortalamasının standart hatası ve %95 t aralığı (n = 3, serbestlik derecesi 2)
    from scipy.stats import t as t_dag
    tq = t_dag.ppf(0.975, 2)
    for ad in MODELLER:
        a = np.array(oz[f"{ad}_FP32"])[:, 0]; se = a.std(ddof=1) / np.sqrt(len(a))
        print(f"(g) {MODELLER[ad]}: s {a.std(ddof=1):.4f}; s/kök3 {se:.4f}; t(0,975; 2) {tq:.3f}; yarı genişlik {tq * se:.3f}; aralık [{a.mean() - tq * se:.2f}; {a.mean() + tq * se:.2f}]")
    # (h) kaçan kutu oranları (Bölüm 5: kaçan / toplam; küçük 19, orta 380, büyük 270)
    for ad, fn in (("YOLO26n", (19, 254, 167)), ("RT-DETR-R18", (14, 107, 57)), ("D-FINE-nano", (9, 104, 29))):
        print(f"(h) {ad}: kaçan oranı küçük {fn[0] / 19:.3f}, orta {fn[1] / 380:.3f}, büyük {fn[2] / 270:.3f}")
    # (f) NMS'siz ve NMS'li YOLO26n son işleme farkı ve bellek oranı
    print(f"(f) son işleme: 2,21 - 1,05 = {2.21 - 1.05:.2f} ms; ağırlık FP32/FP16 RT-DETR-R18 = {76.6 / 38.3:.2f}; parametre başına bayt = {76.6 * 2 ** 20 / 20.08e6:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", default="hepsi", choices=["hazirla", "egit", "olc", "elle", "hepsi"])
    ap.add_argument("--model", default="hepsi", choices=["hepsi", "yolo26", "rtdetr", "dfine", "yolo26_sizinti"])
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"torch {torch.__version__}; GPU {torch.cuda.get_device_name(0)}")
    import ultralytics, transformers
    print(f"ultralytics {ultralytics.__version__}; transformers {transformers.__version__}; EPOCH {EPOCH}, yığın {BS}, tohumlar {TOHUMLAR}")
    if a.asama in ("hazirla", "hepsi") and not (CALISMA / "meta.json").exists():
        hazirla()
    if a.asama in ("egit", "hepsi"):
        for md in (["yolo26", "rtdetr", "dfine", "yolo26_sizinti"] if a.model == "hepsi" else [a.model]):
            egit(md)
    if a.asama in ("olc", "hepsi"):
        olc()
    if a.asama in ("elle", "hepsi"):
        elle()
    print(f"\nToplam süre: {time.time() - t0:.1f} sn")
