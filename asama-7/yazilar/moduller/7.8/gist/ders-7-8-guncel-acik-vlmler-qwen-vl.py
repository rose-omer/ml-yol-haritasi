"""Ders 0031 — Güncel açık VLM'ler ve Qwen-VL ailesi.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py ^
        asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0031_qwen_vl.py
Model: Qwen/Qwen2.5-VL-3B-Instruct, dil modeli 4-bit NF4 (bitsandbytes), görü kodlayıcı bfloat16.
Tohum sabit; üretim açgözlü (do_sample=False). Çıktı: kod/cikti/0031_*.png.
"""
import json
import math
import platform
import re
import sys
import time
import types
from functools import partial
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import transformers  # noqa: E402
import bitsandbytes  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import (AutoProcessor, BitsAndBytesConfig,  # noqa: E402
                          Qwen2_5_VLForConditionalGeneration)
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (  # noqa: E402
    Qwen2_5_VLModel, Qwen2_5_VLRotaryEmbedding)
from transformers.vision_utils import get_vision_window_index  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[2]
CIKTI = KOK / "asama-7" / "kod" / "cikti"
CIKTI.mkdir(parents=True, exist_ok=True)
VERI = KOK / "asama-4" / "veri" / "opencv"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
torch.manual_seed(0)
np.random.seed(0)


def esik(ad, deger, sinir, kucuk=True):
    """Ölçülen değeri ve eşiği yazar; eşik aşılırsa betiği durdurur."""
    gecti = deger <= sinir if kucuk else deger >= sinir
    isaret = "<=" if kucuk else ">="
    print(f"{ad}: {deger:.6g} (eşik {isaret} {sinir:g}) {'GEÇTİ' if gecti else 'KALDI'}")
    assert gecti, ad


# ---------------------------------------------------------------------------
# Dersin formülleri (işlemciden bağımsız yazıldı)
# ---------------------------------------------------------------------------
def yeniden_boyut(h, w, f=28, en_az=56 * 56, en_cok=28 * 28 * 1280):
    """Bölüm 3: kenarları f'nin katına yuvarla, piksel sayısını [en_az, en_cok] aralığına sok."""
    h2, w2 = f * round(h / f), f * round(w / f)
    if h2 * w2 > en_cok:                       # fazla büyük: oranı koruyarak küçült
        beta = math.sqrt(h * w / en_cok)
        h2 = max(f, f * math.floor(h / beta / f))
        w2 = max(f, f * math.floor(w / beta / f))
    elif h2 * w2 < en_az:                      # fazla küçük: oranı koruyarak büyüt
        beta = math.sqrt(en_az / (h * w))
        h2 = f * math.ceil(h * beta / f)
        w2 = f * math.ceil(w * beta / f)
    return h2, w2


def gorsel_token(h, w, p=14, m=2, **kw):
    """Bölüm 4: N_yama = (H'/p)(W'/p); LLM'e giden token = N_yama / m^2."""
    h2, w2 = yeniden_boyut(h, w, f=p * m, **kw)
    return h2, w2, (h2 // p) * (w2 // p), (h2 // (p * m)) * (w2 // (p * m))


def mrope_kimlik(turler, gridler, m=2):
    """Bölüm 6: her token için (t, h, w) konum kimliği.
    turler: 0 metin, 1 görüntü token'ı. gridler: her görüntü için (t, h, w) yama ızgarası."""
    kimlik, pos, i, g = [], 0, 0, iter(gridler)
    while i < len(turler):
        j = i
        while j < len(turler) and turler[j] == turler[i]:
            j += 1
        n = j - i
        if turler[i] == 0:                     # metin: üç bileşen eşit, 1B RoPE ile aynı
            for k in range(n):
                kimlik.append((pos + k, pos + k, pos + k))
            pos += n
        else:                                  # görüntü: t sabit, h satır, w sütun
            t, gh, gw = next(g)
            gh, gw = gh // m, gw // m
            assert t * gh * gw == n
            for tt in range(t):
                for r in range(gh):
                    for c in range(gw):
                        kimlik.append((pos + tt, pos + r, pos + c))
            pos += max(gh, gw)                 # sonraki metin en büyük kimliğin bir fazlasından başlar
        i = j
    return torch.tensor(kimlik).T             # (3, T)


def nf4_bit(blok=64, ikinci_blok=256):
    """Bölüm 10: çift nicemlemeli NF4'te parametre başına bit."""
    return 4 + 8 / blok + 32 / (blok * ikinci_blok)


print(f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}, "
      f"bitsandbytes {bitsandbytes.__version__}, OpenCV {cv2.__version__}, NumPy {np.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
yol = Path(snapshot_download(MODEL, local_files_only=True))   # model önceden indirildi
islemci = AutoProcessor.from_pretrained(MODEL)
ip = islemci.image_processor
yapi = json.loads((yol / "config.json").read_text())
EN_AZ, EN_COK = ip.size["shortest_edge"], ip.size["longest_edge"]
print(f"İşlemci: patch_size={ip.patch_size}, merge_size={ip.merge_size}, "
      f"temporal_patch_size={ip.temporal_patch_size}, min_pixels={EN_AZ}, max_pixels={EN_COK}")


def isle(img_rgb, soru, en_cok=None):
    """Sohbet şablonu + işlemci. en_cok verilirse max_pixels o olur."""
    mesaj = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": soru}]}]
    metin = islemci.apply_chat_template(mesaj, add_generation_prompt=True, tokenize=False)
    ek = {} if en_cok is None else {"size": {"shortest_edge": EN_AZ, "longest_edge": en_cok}}
    return metin, islemci(text=[metin], images=[Image.fromarray(img_rgb)], return_tensors="pt", **ek)


# ---------------------------------------------------------------------------
print("\n=== 1. Dinamik çözünürlük: formül ve işlemci aynı token sayısını mı veriyor ===")
bos = lambda h, w: np.full((h, w, 3), 255, np.uint8)  # noqa: E731
durumlar = [("Qwen2-VL örneği 224x224", bos(224, 224)),
            ("messi5.jpg", cv2.cvtColor(cv2.imread(str(VERI / "messi5.jpg")), cv2.COLOR_BGR2RGB)),
            ("fruits.jpg", cv2.cvtColor(cv2.imread(str(VERI / "fruits.jpg")), cv2.COLOR_BGR2RGB)),
            ("building.jpg", cv2.cvtColor(cv2.imread(str(VERI / "building.jpg")), cv2.COLOR_BGR2RGB)),
            ("çok küçük 20x20", bos(20, 20)),
            ("şerit 100x2000", bos(100, 2000)),
            ("büyük 3000x4000", bos(3000, 4000)),
            ("çok büyük 6000x8000", bos(6000, 8000))]
print(f"{'görüntü':24s} {'H x W':>11s} {'H2 x W2':>11s} {'yama':>6s} {'token':>6s} {'grid_thw':>15s} {'pad':>6s} {'oran':>12s}")
fark_say = 0
for ad, img in durumlar:
    h, w = img.shape[:2]
    h2, w2, ny, nt = gorsel_token(h, w, en_az=EN_AZ, en_cok=EN_COK)
    _, girdi = isle(img, "Describe.")
    thw = girdi["image_grid_thw"][0].tolist()
    pad = int((girdi["input_ids"] == yapi["image_token_id"]).sum())
    ny_i, nt_i = int(np.prod(thw)), int(np.prod(thw)) // 4
    fark_say += int(ny_i != ny) + int(nt_i != nt) + int(pad != nt)
    print(f"{ad:24s} {h:>5d}x{w:<5d} {h2:>5d}x{w2:<5d} {ny:>6d} {nt:>6d} {str(thw):>15s} {pad:>6d} "
          f"{w / h:5.3f}->{w2 / h2:5.3f}")
esik("formül ile işlemci arasındaki uyuşmazlık sayısı", fark_say, 0)
print("224x224: 64 görsel token + <|vision_start|> + <|vision_end|> =", gorsel_token(224, 224)[3] + 2,
      "(Qwen2-VL §2.1: 66)")
print("pixel_values satır boyutu:", tuple(isle(bos(224, 224), "x")[1]["pixel_values"].shape),
      "= (yama sayısı, 3 x 2 x 14 x 14 =", 3 * 2 * 14 * 14, ")")
print("üst sınır kolu: 6000x8000 -> ", gorsel_token(6000, 8000, en_az=EN_AZ, en_cok=EN_COK)[:2],
      "; piksel", math.prod(gorsel_token(6000, 8000, en_az=EN_AZ, en_cok=EN_COK)[:2]), "<=", EN_COK)
print("LLaVA-1.5 (336 px, 14 px yama): her görüntü", (336 // 14) ** 2, "token; en-boy oranı 1.000'e zorlanır")

# ---------------------------------------------------------------------------
print("\n=== 2. Pencereli dikkat: pencere sayısı ve dikkat çifti sayısı ===")
vc = yapi["vision_config"]
print(f"ViT: depth={vc['depth']}, window_size={vc['window_size']} px, tam dikkat blokları={vc['fullatt_block_indexes']}")
for ad, (h, w) in [("messi5.jpg", (342, 548)), ("448x448", (448, 448)), ("büyük 3000x4000", (3000, 4000))]:
    h2, w2, ny, nt = gorsel_token(h, w, en_az=EN_AZ, en_cok=EN_COK)
    gh, gw = h2 // 14, w2 // 14
    pen = vc["window_size"] // 14                              # 112 / 14 = 8 yama
    n_pen = math.ceil(gh / pen) * math.ceil(gw / pen)
    _, cu = get_vision_window_index(torch.tensor([[1, gh, gw]]), 2, vc["window_size"], 14)
    boylar = (cu[1:] - cu[:-1]).tolist()
    assert len(boylar) == n_pen and sum(boylar) == ny
    tam = ny ** 2
    pencere = sum(b * b for b in boylar)
    L_tam = len(vc["fullatt_block_indexes"])
    oran = vc["depth"] * tam / ((vc["depth"] - L_tam) * pencere + L_tam * tam)
    print(f"{ad:16s} yama {gh}x{gw}={ny:6d}  pencere {n_pen:4d} (HF {len(boylar):4d})  "
          f"tam N^2={tam:.3e}  pencere toplamı={pencere:.3e}  katman oranı {tam / pencere:7.1f}  32 blokta {oran:5.2f}")

# ---------------------------------------------------------------------------
print("\n=== 3. M-RoPE konum kimlikleri ===")
kucuk = cv2.resize(cv2.cvtColor(cv2.imread(str(VERI / "messi5.jpg")), cv2.COLOR_BGR2RGB), (112, 84))
metin, girdi = isle(kucuk, "Kaç kişi var?")
ids = girdi["input_ids"]
turler = (ids[0] == yapi["image_token_id"]).int().tolist()
thw = girdi["image_grid_thw"]
benim = mrope_kimlik(turler, thw.tolist())
# HF'nin get_rope_index'i yalnız config kullanır; modeli yüklemeden çağırıyoruz.
from transformers import AutoConfig  # noqa: E402
cfg = AutoConfig.from_pretrained(MODEL)
sahte = types.SimpleNamespace(config=cfg)
sahte.get_vision_position_ids = partial(Qwen2_5_VLModel.get_vision_position_ids, sahte)
hf_kim, delta = Qwen2_5_VLModel.get_rope_index(sahte, ids, torch.tensor([turler]), image_grid_thw=thw)
esik("elle M-RoPE kimliği ile HF get_rope_index farkı (en büyük)", (benim - hf_kim[:, 0]).abs().max().item(), 0)
print("grid_thw (yama):", thw[0].tolist(), "-> LLM ızgarası 1 x", thw[0, 1].item() // 2, "x", thw[0, 2].item() // 2,
      "; dizi uzunluğu", ids.shape[1], "; en büyük kimlik", benim.max().item(), "; rope_delta", delta.item())
tok = [repr(islemci.tokenizer.decode([t])) for t in ids[0].tolist()]
ilk_img = turler.index(1)
son_img = len(turler) - 1 - turler[::-1].index(1)
print(f"{'i':>3s} {'token':>20s} {'t':>4s} {'h':>4s} {'w':>4s}")
for i in list(range(ilk_img - 3, ilk_img + 5)) + list(range(son_img - 1, son_img + 4)):
    print(f"{i:>3d} {tok[i]:>20s} {benim[0, i].item():>4d} {benim[1, i].item():>4d} {benim[2, i].item():>4d}")
metin_maske = torch.tensor(turler) == 0
esik("metin token'larında max|t-h|+|t-w|", (benim[0] - benim[1]).abs()[metin_maske].max().item()
     + (benim[0] - benim[2]).abs()[metin_maske].max().item(), 0)

tc = cfg.text_config
rot = Qwen2_5_VLRotaryEmbedding(config=tc)
bolum = rot.mrope_section
print("mrope_section:", bolum, "toplam", sum(bolum), "= head_dim/2 =", tc.hidden_size // tc.num_attention_heads // 2,
      "; rope_theta", tc.rope_parameters["rope_theta"])
x = torch.zeros(1, 1, dtype=torch.float32)
cos_m, sin_m = rot(x, hf_kim)                         # (1, T, 128)
p1 = benim[0].float()                                 # metinde t = h = w = p: 1B RoPE'nin konumu bu kimliktir
frek = p1[:, None] * rot.inv_freq[None]
cos_1 = torch.cat([frek, frek], -1).cos()
esik("metin token'larında M-RoPE cos ile 1B RoPE cos farkı", (cos_m[0][metin_maske] - cos_1[metin_maske]).abs().max().item(), 0)
# Elle kurulum: frekans k, bolum'e göre t, h ya da w kimliğiyle çarpılır; yarı bölünmüş düzende iki kez yazılır.
bilesen = torch.cat([torch.full((n,), b) for b, n in enumerate(bolum)])     # (64,) 0=t, 1=h, 2=w
aci = benim[bilesen].T.float() * rot.inv_freq[None]                          # (T, 64)
cos_elle = torch.cat([aci, aci], -1).cos()
esik("bütün token'larda elle M-RoPE cos ile HF cos farkı", (cos_elle - cos_m[0]).abs().max().item(), 1e-6)
print("frekans -> bileşen:", "".join("thw"[b] for b in bilesen.tolist()))
i = ilk_img + 6
print(f"token {i} (t,h,w)={tuple(benim[:, i].tolist())}: açı_0 = {aci[i, 0].item():.4f} (t ile), "
      f"açı_16 = {aci[i, 16].item():.6f} (h ile), açı_40 = {aci[i, 40].item():.3e} (w ile)")

# ---------------------------------------------------------------------------
print("\n=== 3b. Önek-LM (PaliGemma 2) dikkat maskesi ===")


def onek_lm_maske(P, T):
    """M[i, j] = 1 ise i. konum j'ye bakar: j <= i (nedensel) ya da j < P (önek çift yönlü)."""
    i, j = torch.arange(T)[:, None], torch.arange(T)[None]
    return ((j <= i) | (j < P)).int()


M = onek_lm_maske(3, 6)
print(M.numpy())
ned = torch.tril(torch.ones(6, 6, dtype=torch.int))
print("önek içi tamamen 1:", bool(M[:3, :3].all()), "; sonek nedensel:", bool((M[3:, 3:] == ned[3:, 3:]).all()),
      "; önek sonekin geleceğine bakmaz:", bool((M[:3, 3:] == 0).all()))
print("izin verilen çift: önek-LM", int(M.sum()), ", nedensel", int(ned.sum()), ", tam çift yönlü", 36)

# ---------------------------------------------------------------------------
print("\n=== 4. Model: 4-bit NF4 yükleme ve bellek ===")
param = {"visual": 0, "embed": 0, "dil": 0}
for dosya in sorted(yol.glob("*.safetensors")):
    with safe_open(str(dosya), "pt") as f:
        for k in f.keys():
            n = math.prod(f.get_slice(k).get_shape())
            if k.startswith("visual."):
                param["visual"] += n
            elif "embed_tokens" in k or "lm_head" in k:
                param["embed"] += n
            else:
                param["dil"] += n
P = sum(param.values())
print(f"Parametre: görü {param['visual'] / 1e9:.3f} B, gömme {param['embed'] / 1e9:.3f} B, "
      f"dil blokları {param['dil'] / 1e9:.3f} B, toplam {P / 1e9:.3f} B")
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
nicem = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["model.visual", "lm_head"])  # ad baştan eşleşir
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, quantization_config=nicem,
                                                           dtype=torch.bfloat16, device_map="cuda:0")
model.eval()
print(f"Yükleme {time.time() - t0:.1f} s; get_memory_footprint {model.get_memory_footprint() / 2**30:.3f} GiB")
dort_bit = [n for n, mod in model.named_modules() if isinstance(mod, bitsandbytes.nn.Linear4bit)]
print(f"4-bit katman: {len(dort_bit)}; görü kodlayıcıda {sum('visual' in n for n in dort_bit)}")
kuram = (param["dil"] * nf4_bit() / 8 + (param["visual"] + param["embed"]) * 2) / 2**30
print(f"Kuram: dil blokları {nf4_bit():.4f} bit/param, görü + gömme bfloat16 -> {kuram:.3f} GiB")
esik("ölçülen ile kuramsal ağırlık belleğinin bağıl farkı",
     abs(model.get_memory_footprint() / 2**30 - kuram) / kuram, 0.05)
# Gömme 4-bit'e çevrilmez ve tied lm_head ile paylaşılır (3B'de tie_word_embeddings).
print("tie_word_embeddings:", cfg.text_config.tie_word_embeddings if hasattr(cfg.text_config, "tie_word_embeddings") else cfg.tie_word_embeddings)


def uret(girdi, n=256):
    girdi = girdi.to("cuda:0")
    with torch.inference_mode():
        cikti = model.generate(**girdi, max_new_tokens=n, do_sample=False)
    return islemci.batch_decode(cikti[:, girdi["input_ids"].shape[1]:], skip_special_tokens=True)[0]


# ---------------------------------------------------------------------------
print("\n=== 5. Görüntü sorusu, mutlak koordinatlı kutu ve nokta ===")
bgr = cv2.imread(str(VERI / "messi5.jpg"))
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
H, W = rgb.shape[:2]
_, girdi = isle(rgb, "Bu görüntüde ne oluyor? Tek cümleyle Türkçe cevap ver.")
t0 = time.time()
print("Cevap:", uret(girdi, 64).strip(), f"({time.time() - t0:.1f} s)")
soru_kutu = "Locate every person and the ball in the image, output their bbox coordinates in JSON format."
_, girdi = isle(rgb, soru_kutu)
H2, W2 = (girdi["image_grid_thw"][0, 1:] * 14).tolist()
print(f"Orijinal {W}x{H}; modelin gördüğü {W2}x{H2}; koordinatlar bu ızgarada mutlak piksel")
yanit = uret(girdi, 400)
print("Ham çıktı:", yanit.strip().replace("\n", " "))
kutular = json.loads(re.search(r"\[.*\]", yanit, re.S).group(0))
sx, sy = W / W2, H / H2
ciz = bgr.copy()
for k in kutular:
    x1, y1, x2, y2 = k["bbox_2d"]
    assert 0 <= x1 < x2 <= W2 and 0 <= y1 < y2 <= H2, k
    o = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
    print(f"  {k.get('label', '?'):10s} model {k['bbox_2d']} -> orijinal {o}")
    renk = (0, 140, 255) if "ball" in k.get("label", "") else (60, 200, 60)
    cv2.rectangle(ciz, (o[0], o[1]), (o[2], o[3]), renk, 2)
    cv2.putText(ciz, k.get("label", "?"), (o[0], max(12, o[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 1)
esik("kutu sayısı", len(kutular), 2, kucuk=False)
_, girdi = isle(rgb, "Point to the ball in the image. Output a JSON list with one object that has the key point_2d as [x, y] and the key label.")
yanit = uret(girdi, 64)
print("Nokta ham çıktı:", yanit.strip().replace("\n", " "))
nokta = json.loads(re.search(r"\[.*\]|\{.*\}", yanit, re.S).group(0))
nokta = nokta[0] if isinstance(nokta, list) else nokta
if "point_2d" in nokta:
    px, py = nokta["point_2d"]
else:                                           # model nokta yerine kutu verdi: merkezi al, bunu yaz
    x1, y1, x2, y2 = nokta["bbox_2d"]
    px, py = (x1 + x2) // 2, (y1 + y2) // 2
    print("  uyarı: model point_2d yerine bbox_2d döndürdü; kutu merkezi kullanıldı")
print(f"  nokta model ({px}, {py}) -> orijinal ({round(px * sx)}, {round(py * sy)})")
cv2.circle(ciz, (round(px * sx), round(py * sy)), 6, (0, 0, 255), -1)
cv2.imwrite(str(CIKTI / "0031_kutular.png"), ciz)
print("Kaydedildi: kod/cikti/0031_kutular.png")

# ---------------------------------------------------------------------------
print("\n=== 6. Çözünürlük ve küçük metin: aynı görüntü, dört token bütçesi ===")
tuval = np.full((1344, 1344, 3), 255, np.uint8)
cv2.rectangle(tuval, (80, 80), (1264, 1264), (40, 40, 40), 3)
cv2.putText(tuval, "DEPO ETIKETI", (420, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
cv2.putText(tuval, "SERI NO: 48A7-K93", (560, 900), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
(tw, th), _ = cv2.getTextSize("SERI NO: 48A7-K93", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
print(f"Tuval 1344x1344; küçük satırın büyük harf yüksekliği {th} px")
soru_ocr = "What is the serial number (SERI NO) written in the image? Answer with the serial number only."
olcum = []
for butce in [64, 256, 1024, 2304]:
    en_cok = butce * 28 * 28
    _, girdi = isle(tuval, soru_ocr, en_cok=en_cok)
    thw = girdi["image_grid_thw"][0].tolist()
    nt = thw[1] * thw[2] // 4
    olcek = thw[1] * 14 / 1344
    g = girdi.to("cuda:0")
    with torch.inference_mode():
        model(**g)                                           # ısınma
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model(**g)                                           # yalnız prefill
        torch.cuda.synchronize()
        sure = time.time() - t0
    tepe = torch.cuda.max_memory_allocated() / 2**30
    cevap = uret(girdi, 24).strip()
    dogru = "48A7-K93" in cevap.replace(" ", "")
    olcum.append((nt, sure, tepe, dogru))
    print(f"bütçe {butce:5d}: ızgara {thw}, görsel token {nt:5d}, satır yüksekliği ~{th * olcek:4.1f} px, "
          f"prefill {sure * 1000:7.1f} ms, tepe {tepe:5.2f} GiB, cevap '{cevap}' -> {'DOĞRU' if dogru else 'YANLIŞ'}")
tepe_genel = max(o[2] for o in olcum)
esik("tepe GPU belleği (GiB)", tepe_genel, 6.0)

# ---------------------------------------------------------------------------
print("\n=== 7. 16 GB GPU için bellek hesabı (Qwen2.5-VL Tablo 1) ===")
lisans = re.search(r"^license(?:_name)?:\s*(\S+)", (yol / "README.md").read_text(encoding="utf-8"), re.M)
print("Model kartındaki lisans (README.md):", lisans.group(1) if lisans else "bulunamadı")
V = 151646                                                   # sözlük boyutu (Tablo 1)
modeller = {  # ad: (ViT, dil toplamı, gömme+lm_head, katman, KV başlık, başlık boyutu)
    "3B (ölçülen)": (param["visual"], param["dil"] + param["embed"], param["embed"], 36, 2, 128),
    "7B": (0.675e9, 7.6e9, 2 * V * 3584, 28, 4, 128),       # ViT ve dil boyutu: Qwen2-VL Tablo 1
    "72B": (0.675e9, 72e9, 2 * V * 8192, 80, 8, 128)}       # gömme bağlı değil: giriş + çıkış
T = 8192
print(f"{'model':14s} {'ağırlık':>11s} {'KV/token':>10s} {'KV (8K, bf16)':>14s} {'toplam':>11s}  16 GB'a sığar mı")
for ad, (pv, pd, pg, L, hkv, dh) in modeller.items():
    w4 = ((pd - pg) * nf4_bit() / 8 + (pv + pg) * 2) / 2**30   # bloklar NF4; ViT ve gömme bfloat16
    kv_tok = 2 * L * hkv * dh * 2
    kv = kv_tok * T / 2**30
    top = w4 + kv + 1.0                                      # +1 GiB aktivasyon ve CUDA bağlamı payı
    print(f"{ad:14s} {w4:7.2f} GiB {kv_tok / 1024:7.0f} KiB {kv:10.2f} GiB {top:7.2f} GiB  {'evet' if top < 16 else 'hayır'}")

# ---------------------------------------------------------------------------
kenar = np.unique(np.round(np.logspace(np.log10(28), np.log10(5000), 300)).astype(int))
tok_v = [gorsel_token(k, k, en_az=EN_AZ, en_cok=EN_COK)[3] for k in kenar]
tok_s = [gorsel_token(k, k, en_az=EN_AZ, en_cok=1280 * 28 * 28)[3] for k in kenar]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(kenar, tok_v, label="Qwen2.5-VL, max_pixels=12 845 056")
ax[0].loglog(kenar, tok_s, "--", label="max_pixels=1280·28²")
for y, ad in [(576, "LLaVA-1.5 (336 px): 576"), (256, "Gemma 3: 256"), (32, "BLIP-2 Q-Former: 32")]:
    ax[0].axhline(y, color="gray", lw=0.8, ls=":")
    ax[0].text(30, y * 1.12, ad, fontsize=8, color="dimgray")
ax[0].set_xlabel("kare görüntünün kenarı (piksel)")
ax[0].set_ylabel("LLM'e giden görsel token")
ax[0].set_title("Dinamik çözünürlük: token ~ (kenar/28)²")
ax[0].legend(fontsize=8, loc="lower right")
nt_l = [o[0] for o in olcum]
ax[1].plot(nt_l, [o[1] * 1000 for o in olcum], "o-", label="prefill süresi (ms)")
for o in olcum:
    ax[1].annotate("doğru" if o[3] else "yanlış", (o[0], o[1] * 1000), textcoords="offset points",
                   xytext=(4, -12), fontsize=8)
ax[1].set_xscale("log")
ax[1].set_xlabel("görsel token (aynı 1344x1344 tuval)")
ax[1].set_ylabel("prefill süresi (ms)")
ax2 = ax[1].twinx()
ax2.plot(nt_l, [o[2] for o in olcum], "s--", color="tab:orange", label="tepe bellek (GiB)")
ax2.set_ylabel("tepe GPU belleği (GiB)")
ax[1].set_title("Token bütçesi: maliyet ve küçük metin okuma")
fig.tight_layout()
fig.savefig(CIKTI / "0031_token_butcesi.png", dpi=130)
print("\nKaydedildi: kod/cikti/0031_token_butcesi.png")
