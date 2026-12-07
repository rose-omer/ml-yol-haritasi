"""Ders 0032 — VLM ile video anlama.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0032_video_vlm.py > asama-7/kod/cikti/0032_cikti.txt
Model: Qwen/Qwen2.5-VL-3B-Instruct, dil kısmı 4-bit NF4, görü kodlayıcı bf16. Tepe bellek 6 GB altında.
Video: asama-4/veri/opencv/vtest.avi (795 kare, 10 FPS, 768x576). Tohum sabit (32).
Çıktı: kod/cikti/0032_cikti.txt ve 0032_*.png. "--yalniz-cpu" bayrağı model yüklenmeden önce durur (1, 2, 4a).
"""
import math
import platform
import re
import sys
import time
import warnings
from pathlib import Path

import av
import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import bitsandbytes  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor  # noqa: E402
from transformers.video_utils import VideoMetadata  # noqa: E402

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()

KOK = Path(__file__).resolve().parents[2]
VIDEO = KOK / "asama-4" / "veri" / "opencv" / "vtest.avi"
BABUN = KOK / "asama-4" / "veri" / "opencv" / "baboon.jpg"
CIKTI = Path(__file__).resolve().parent / "cikti"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
TOHUM = 32
H, W = 252, 336          # 28'in katı: 9 x 12 birleşik token / ızgara
VIDEO_TOKEN_ID = 151656  # <|video_pad|>


def kontrol(ad, kosul, ayrinti=""):
    """Doğrulama satırı yazar; koşul tutmazsa betiği durdurur."""
    print(f"  [{'TAMAM' if kosul else 'HATA'}] {ad}{(' — ' + ayrinti) if ayrinti else ''}")
    if not kosul:
        sys.exit(1)


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------------------
# 1. Kare çıkarma ve örnekleme
# ---------------------------------------------------------------------------
def pyav_oku(yol, boyut=(W, H)):
    """FFmpeg (PyAV) ile bütün kareleri çözer; küçültülmüş RGB kare ve zaman damgası döndürür."""
    kareler, zaman = [], []
    with av.open(str(yol)) as kap:
        akis = kap.streams.video[0]
        fps = float(akis.average_rate)
        for kare in kap.decode(akis):
            rgb = kare.to_ndarray(format="rgb24")
            kareler.append(cv2.resize(rgb, boyut, interpolation=cv2.INTER_AREA))
            zaman.append(float(kare.pts * akis.time_base))
    return np.stack(kareler), np.array(zaman), fps


def iki_okuyucu_karsilastir(yol):
    """PyAV ve OpenCV'yi aynı anda kare kare okur; kare sayısını ve piksel farkını döndürür."""
    kap = av.open(str(yol))
    cap = cv2.VideoCapture(str(yol))
    n, en_fark = 0, 0.0
    for kare in kap.decode(video=0):
        ok, bgr = cap.read()
        if not ok:
            break
        a = kare.to_ndarray(format="rgb24").astype(np.int16)
        b = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.int16)
        en_fark = max(en_fark, float(np.abs(a - b).mean()))
        n += 1
    kalan = 0
    while cap.read()[0]:
        kalan += 1
    fps_cv = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    kap.close()
    return n, kalan, en_fark, fps_cv


def duzgun_indeks(n, k):
    """Düzgün örnekleme: n kareyi k eşit parçaya böl, her parçanın orta karesini al."""
    return np.floor((np.arange(k) + 0.5) * n / k).astype(int)


def sabit_fps_indeks(n, f, fs):
    """Sabit FPS örnekleme: f FPS'lik videodan fs FPS ile kare al (ilk kare 0)."""
    adim = f / fs
    m = int(math.floor(n / adim))
    return np.floor(np.arange(m) * adim).astype(int)


def histogram(kare):
    hsv = cv2.cvtColor(kare, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256]).ravel()
    return h / h.sum()


def sahne_farki(kareler):
    """Ardışık kareler arasında histogram toplam değişim uzaklığı: d_t = 1/2 * sum |h_t - h_{t-1}|."""
    hs = [histogram(k) for k in kareler]
    return np.array([0.0] + [0.5 * np.abs(hs[t] - hs[t - 1]).sum() for t in range(1, len(hs))])


def montaj(kareler):
    """Bilinen kesme noktalı test videosu: vtest 0-99, babun görüntüsünde kayan kırpma 50 kare, vtest 400-499."""
    babun = cv2.cvtColor(cv2.imread(str(BABUN)), cv2.COLOR_BGR2RGB)
    orta = []
    for i in range(50):
        x = 20 + 2 * i
        orta.append(cv2.resize(babun[60:60 + 300, x:x + 400], (W, H), interpolation=cv2.INTER_AREA))
    return np.concatenate([kareler[0:100], np.stack(orta), kareler[400:500]]), [100, 150]


# ---------------------------------------------------------------------------
# 2. Token bütçesi
# ---------------------------------------------------------------------------
def video_token_sayisi(k, h, w, yama=14, birlestir=2, zaman=2):
    """Qwen2/2.5-VL: k kare, h x w (28'in katı) -> LLM'e giren video token sayısı (özel token'lar hariç)."""
    gt = math.ceil(k / zaman)
    return gt * (h // (yama * birlestir)) * (w // (yama * birlestir))


def butce_tablosu():
    print("  süre(s)  FPS  kare  çözünürlük  token/ızgara  video token  32K'ya sığar mı")
    for sure in (60, 600, 3600):
        for (h, w) in ((448, 448), (224, 224)):
            k = min(768, int(sure * 2))
            k -= k % 2
            n = video_token_sayisi(k, h, w)
            print(f"  {sure:7d}  {2:3d}  {k:4d}  {h}x{w}     {(h // 28) * (w // 28):5d}      {n:9d}   "
                  f"{'evet' if n <= 32768 else 'hayır'}")


# ---------------------------------------------------------------------------
# 4. Zaman kimlikleri
# ---------------------------------------------------------------------------
def qwen25_zaman_kimligi(gt, saniye_izgara, tps=2):
    """Qwen2.5-VL: ızgara j'nin zaman kimliği = floor(j * tps * saniye_izgara) (video başlangıcına göre)."""
    return np.floor(np.arange(gt) * tps * saniye_izgara + 1e-9).astype(int)


def qwen3_damga(indeksler, fps, birlestir=2):
    """Qwen3-VL metin damgası: her iki karelik grubun ilk ve son karesinin zaman ortalaması."""
    t = [i / fps for i in indeksler]
    return [(t[i] + t[i + birlestir - 1]) / 2 for i in range(0, len(t), birlestir)]


# ---------------------------------------------------------------------------
# 5-8. Model yardımcıları
# ---------------------------------------------------------------------------
def model_yukle():
    nic = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=nic, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    model.eval()
    islemci = AutoProcessor.from_pretrained(MODEL)
    return model, islemci


def girdi_kur(islemci, soru, video=None, fps=None, goruntu=None):
    """Sohbet şablonu + video ya da görüntü. Video önceden örneklenmiş karelerdir; fps örnekleme hızıdır."""
    icerik = []
    if video is not None:
        icerik.append({"type": "video"})
    if goruntu is not None:
        icerik.append({"type": "image"})
    icerik.append({"type": "text", "text": soru})
    metin = islemci.apply_chat_template([{"role": "user", "content": icerik}],
                                        add_generation_prompt=True, tokenize=False)
    ek = {}
    if video is not None:
        k = len(video)
        ek.update(videos=[np.ascontiguousarray(video)], do_sample_frames=False, cap_pixels_per_frame=False,
                  video_metadata=[VideoMetadata(total_num_frames=k, fps=fps, frames_indices=list(range(k)))])
    if goruntu is not None:
        ek["images"] = [goruntu]
    return islemci(text=[metin], return_tensors="pt", **ek).to("cuda:0")


@torch.no_grad()
def uret(model, islemci, girdi, n):
    cikti = model.generate(**girdi, max_new_tokens=n, do_sample=False)
    return islemci.batch_decode(cikti[:, girdi["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def harf(cevap):
    m = re.search(r"\b([ABCD])\b", cevap)
    return m.group(1) if m else (cevap[:1].upper() if cevap else "?")


def iou(a, b):
    ic = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    bir = (a[1] - a[0]) + (b[1] - b[0]) - ic
    return ic / bir if bir > 0 else 0.0


def aralik_ayikla(cevap):
    s = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", cevap)]
    return (min(s[0], s[1]), max(s[0], s[1])) if len(s) >= 2 else None


RENK = {"red": (230, 30, 30), "blue": (30, 60, 230), "green": (30, 200, 30), "yellow": (240, 220, 20)}


def kare_ciz(k, renk, x, y, a=44):
    cv2.rectangle(k, (x, y), (x + a, y + a), RENK[renk], -1)


def test_seti(kareler, rng):
    """32 klip (8 s, 80 kare, 10 FPS): 4 soru türü x 8. Her klip vtest'ten rastgele bir kesit + çizim."""
    klipler = []
    secenek = {
        "sira": "Which colored square appears first in the video? A) red B) blue C) green D) yellow",
        "yon": "In which direction does the yellow circle move? A) left to right B) right to left "
               "C) top to bottom D) bottom to top",
        "sayi": "How many separate times does a green square appear in the video? A) 1 B) 2 C) 3 D) 4",
        "statik": "What color is the rectangle in the top-left corner? A) red B) green C) blue D) yellow",
    }
    for tur in ("sira", "yon", "sayi", "statik"):
        for i in range(8):
            bas = int(rng.integers(0, len(kareler) - 80))
            v = kareler[bas:bas + 80].copy()
            if tur == "sira":
                ilk = "red" if i % 2 == 0 else "blue"
                ikinci = "blue" if ilk == "red" else "red"
                t1 = int(rng.integers(5, 30))      # 0,5-3,0 s
                t2 = int(rng.integers(45, 65))     # 4,5-6,5 s
                for (t, r) in ((t1, ilk), (t2, ikinci)):
                    x, y = int(rng.integers(20, W - 70)), int(rng.integers(20, H - 70))
                    for j in range(t, t + 10):
                        kare_ciz(v[j], r, x, y)
                cevap = "A" if ilk == "red" else "B"
            elif tur == "yon":
                sag = i % 2 == 0
                y = int(rng.integers(40, H - 40))
                for j in range(80):
                    x = 30 + int((W - 60) * j / 79)
                    cv2.circle(v[j], (x if sag else W - x, y), 20, RENK["yellow"], -1)
                cevap = "A" if sag else "B"
            elif tur == "sayi":
                n = [1, 2, 3][i % 3]
                baslar = {1: [30], 2: [10, 50], 3: [5, 35, 65]}[n]
                for t in baslar:
                    t = t + int(rng.integers(0, 4))
                    x, y = int(rng.integers(20, W - 70)), int(rng.integers(20, H - 70))
                    for j in range(t, min(80, t + 8)):
                        kare_ciz(v[j], "green", x, y)
                cevap = "ABC"[n - 1]
            else:
                r = ["red", "green", "blue", "yellow"][i % 4]
                for j in range(80):
                    cv2.rectangle(v[j], (8, 8), (88, 68), RENK[r], -1)
                cevap = "ABCD"[i % 4]
            klipler.append({"tur": tur, "video": v, "soru": secenek[tur] + "\nAnswer with the option letter only.",
                            "cevap": cevap})
    return klipler


def olay_klibi(kareler, rng):
    """16 s (160 kare) klip; kırmızı kare [s, e] aralığında görünür (0,5 s adımlı)."""
    bas = int(rng.integers(0, len(kareler) - 160))
    v = kareler[bas:bas + 160].copy()
    s = 0.5 * int(rng.integers(2, 20))          # 1,0-9,5 s
    e = s + 0.5 * int(rng.integers(4, 11))      # 2-5 s sürer
    x, y = int(rng.integers(20, W - 70)), int(rng.integers(20, H - 70))
    for j in range(int(round(s * 10)), int(round(e * 10))):
        kare_ciz(v[j], "red", x, y)
    return v, (s, e)


ZAMAN_SORUSU = ("Locate the time interval in which the red square is visible. "
                "Answer with two numbers in seconds, start and end, e.g. '2.0 - 5.5'.")


@torch.no_grad()
def prefill_olc(model, girdi, tekrar=3):
    """Görü kodlayıcı + dil modeli ön doldurma süresi (ms, medyan) ve tepe bellek artışı (GB)."""
    sureler = []
    taban = torch.cuda.memory_allocated()
    tepe_guncelle()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(tekrar):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(**girdi, logits_to_keep=1, use_cache=True)
        torch.cuda.synchronize()
        sureler.append(1000 * (time.perf_counter() - t0))
    tepe = (torch.cuda.max_memory_allocated() - taban) / 1e9
    tepe_guncelle()
    return float(np.median(sureler)), tepe


TEPE = {"ayrilan": 0}


def tepe_guncelle():
    """Süreç boyunca PyTorch'un ayırdığı (reserved) en büyük belleği tutar; ölçüm sıfırlamalarından etkilenmez."""
    TEPE["ayrilan"] = max(TEPE["ayrilan"], torch.cuda.max_memory_reserved())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(TOHUM)
    rng = np.random.default_rng(TOHUM)
    CIKTI.mkdir(exist_ok=True)
    print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__} | "
          f"bitsandbytes {bitsandbytes.__version__} | av {av.__version__} | OpenCV {cv2.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    t_bas = time.time()

    # ------------------------------------------------------------------ 1
    baslik("1. Kare çıkarma: FFmpeg (PyAV) ve OpenCV")
    n_av, kalan_cv, fark, fps_cv = iki_okuyucu_karsilastir(VIDEO)
    print(f"  PyAV kare: {n_av}, OpenCV fazladan kare: {kalan_cv}, en büyük ortalama piksel farkı: {fark:.3f}")
    kontrol("iki okuyucu aynı sayıda kare verir", kalan_cv == 0 and n_av == 795, f"{n_av} kare")
    kontrol("iki okuyucunun kareleri aynı (ortalama mutlak fark < 1 gri düzey)", fark < 1.0, f"{fark:.3f}")
    kareler, zaman, fps = pyav_oku(VIDEO)
    print(f"  FPS = {fps}, süre = {len(kareler) / fps:.1f} s, küçültülmüş kare {kareler.shape}")
    kontrol("zaman damgası t_i = i / f", np.allclose(zaman, np.arange(len(zaman)) / fps), f"t_1 = {zaman[1]:.3f} s")

    baslik("1b. Örnekleme: düzgün, sabit FPS, sahne değişimi")
    i8 = duzgun_indeks(len(kareler), 8)
    print(f"  düzgün k=8 indeks: {i8.tolist()}")
    print(f"  zaman (s):         {[round(x, 1) for x in (i8 / fps).tolist()]}")
    kontrol("düzgün indeks elle örnekle aynı", i8.tolist() == [49, 149, 248, 347, 447, 546, 645, 745])
    i2 = sabit_fps_indeks(len(kareler), fps, 2)
    cift = len(i2) - len(i2) % 2
    isl = AutoProcessor.from_pretrained(MODEL)
    hf_ind = isl.video_processor.sample_frames(metadata=VideoMetadata(total_num_frames=795, fps=10.0), fps=2)
    print(f"  sabit 2 FPS: {len(i2)} kare (ilk {i2[:4].tolist()}, son {i2[-1]}), çift sayıya kırpılmış {cift}")
    print(f"  transformers sample_frames(fps=2): {len(hf_ind)} kare, son indeks {int(hf_ind[-1])}")
    kontrol("sabit FPS kare sayısı = floor(N * fs / f), çifte kırpılınca işlemciyle aynı",
            len(i2) == 159 and cift == len(hf_ind) == 158)

    mt, kesme = montaj(kareler)
    d = sahne_farki(mt)
    esik = 0.4
    bulunan = [int(t) for t in np.where(d > esik)[0]]
    ic = np.delete(d, kesme + [0])
    print(f"  montaj: {len(mt)} kare, gerçek kesme {kesme}, bulunan {bulunan}")
    print(f"  sahne içi en büyük d = {ic.max():.3f}, kesmelerde d = {[round(float(d[t]), 3) for t in kesme]}, eşik {esik}")
    kontrol("sahne değişimi kesmeleri tam bulur", bulunan == kesme)
    anahtar = [0] + bulunan
    print(f"  sahne başına anahtar kare: {anahtar} -> 3 sahne, 3 kare (düzgün k=3 olsaydı: "
          f"{duzgun_indeks(len(mt), 3).tolist()})")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(d, lw=1.2, color="#1f77b4")
    ax.axhline(esik, color="#d62728", ls="--", lw=1, label=f"eşik {esik}")
    for t in kesme:
        ax.axvline(t, color="#7f7f7f", ls=":", lw=1)
    ax.set_xlabel("kare indeksi (10 FPS)")
    ax.set_ylabel("histogram farkı d_t")
    ax.set_title("Sahne değişimi: ardışık kare HSV histogram farkı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_sahne_degisimi.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------ 2
    baslik("2. Token bütçesi hesaplayıcı")
    for (k, h, w) in ((2, 252, 336), (8, 252, 336), (9, 252, 336), (16, 448, 448), (32, 224, 224), (6, 476, 840)):
        v = rng.integers(0, 255, (k, h, w, 3), dtype=np.uint8)
        metin = isl.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "?"}]}],
                                        add_generation_prompt=True, tokenize=False)
        o = isl(text=[metin], videos=[v], do_sample_frames=False, cap_pixels_per_frame=False, return_tensors="pt",
                video_metadata=[VideoMetadata(total_num_frames=k, fps=2.0, frames_indices=list(range(k)))])
        gercek = int((o["input_ids"] == VIDEO_TOKEN_ID).sum())
        formul = video_token_sayisi(k, h, w)
        print(f"  k={k:2d} {h}x{w}: ızgara {o['video_grid_thw'][0].tolist()}, formül {formul}, işlemci {gercek}")
        kontrol(f"k={k} {h}x{w} formül = işlemci", formul == gercek)
    butce_tablosu()
    piksel = 24576 * 2 // 768 * 28 * 28
    print(f"  768 kare ve 24576 token: ızgara başına {24576 * 2 // 768} token -> en çok {piksel} piksel "
          f"= {int(math.isqrt(piksel))}^2")
    kontrol("768 kare / 24576 token sınırı 224x224 kareye denk", piksel == 224 * 224)
    kv_token = 2 * 36 * 2 * 128 * 2
    print(f"  KV önbellek (36 katman, 2 KV başlığı, d_h=128, bf16): {kv_token} bayt/token; "
          f"24576 token -> {24576 * kv_token / 2**30:.3f} GiB")

    # ------------------------------------------------------------------ 4 (CPU kısmı)
    baslik("4a. Qwen3-VL metin zaman damgası")
    ind = sabit_fps_indeks(80, 10, 2)
    bizim = qwen3_damga(ind.tolist(), 10.0)
    onlarin = Qwen3VLProcessor._calculate_timestamps(None, ind.tolist(), 10.0, 2)
    print(f"  8 s klip, 2 FPS, indeks {ind.tolist()}")
    print("  " + "".join(f"<{t:.1f} seconds>" for t in bizim[:4]) + " ...")
    kontrol("damga formülü transformers ile aynı", np.allclose(bizim, onlarin))
    for damga in ("<0.2 seconds>", "<12.5 seconds>", "<1234.5 seconds>"):
        print(f"  {damga!r}: {len(isl.tokenizer(damga)['input_ids'])} metin token'ı")

    if "--yalniz-cpu" in sys.argv:
        return
    # ------------------------------------------------------------------ model
    baslik("Model yükleme")
    model, isl = model_yukle()
    print(f"  ağırlık belleği: {torch.cuda.memory_allocated() / 1e9:.2f} GB "
          f"(dil modeli 4-bit NF4, görü kodlayıcı bf16)")
    cfg = model.config
    kv_cfg = 2 * cfg.text_config.num_hidden_layers * cfg.text_config.num_key_value_heads * \
        (cfg.text_config.hidden_size // cfg.text_config.num_attention_heads) * 2
    kontrol("KV bayt/token yapılandırmadan aynı", kv_cfg == kv_token, f"{kv_cfg}")
    tc = cfg.text_config
    dh = tc.hidden_size // tc.num_attention_heads
    katman = 2 * tc.hidden_size ** 2 + 2 * tc.hidden_size * tc.num_key_value_heads * dh + 3 * tc.hidden_size * tc.intermediate_size
    n_dil = tc.num_hidden_layers * katman
    n_gorsel = sum(p_.numel() for p_ in model.model.visual.parameters())
    print(f"  dil modeli: M={tc.num_hidden_layers}, d={tc.hidden_size}, d_ff={tc.intermediate_size}, "
          f"gömme dışı matris parametresi N = {n_dil / 1e9:.3f} milyar; görü kodlayıcı {n_gorsel / 1e6:.1f} milyon")
    print(f"  2NT = 2MdT^2 eşitliği: T = N / (M d) = {n_dil / (tc.num_hidden_layers * tc.hidden_size):.0f} token")
    tps = cfg.vision_config.tokens_per_second
    print(f"  tokens_per_second = {tps}, temporal_patch_size = {cfg.vision_config.temporal_patch_size}")

    # ------------------------------------------------------------------ 3
    baslik("3a. Zamansal 3B yama: görüntü = iki özdeş kare")
    Wp = model.model.visual.patch_embed.proj.weight.detach().float().cpu()   # (1280, 3, 2, 14, 14)
    print(f"  patch_embed çekirdeği: {tuple(Wp.shape)}")
    o = isl(text=[isl.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "?"}]}],
                                          add_generation_prompt=True, tokenize=False)],
            images=[kareler[100]], return_tensors="pt")
    pv = o["pixel_values"].float().reshape(-1, 3, 2, 14, 14)
    kontrol("işlemci görüntüyü iki özdeş kareye çoğaltır", float((pv[:, :, 0] - pv[:, :, 1]).abs().max()) == 0.0)
    uc_b = pv.reshape(len(pv), -1) @ Wp.reshape(1280, -1).T
    iki_b = pv[:, :, 0].reshape(len(pv), -1) @ (Wp[:, :, 0] + Wp[:, :, 1]).reshape(1280, -1).T
    gor = (uc_b - iki_b).abs().max() / uc_b.abs().max()
    oran = float((Wp[:, :, 0] - Wp[:, :, 1]).norm() / (Wp[:, :, 0] + Wp[:, :, 1]).norm())
    print(f"  3B çarpım ile (W0+W1) 2B çarpım arasındaki göreli fark: {gor:.2e}")
    print(f"  ||W0 - W1|| / ||W0 + W1|| = {oran:.3f} (iki zaman dilimi farklı ağırlık taşır)")
    kontrol("3B yama, özdeş karelerde (W0+W1) ile 2B yamaya eşit", gor < 1e-5)

    baslik("3b. Havuzlama ve token birleştirme (gerçek görsel token'lar)")

    @torch.no_grad()
    def ozellik(video, fs):
        g = girdi_kur(isl, "?", video=video, fps=fs)
        z = model.model.get_video_features(g["pixel_values_videos"], g["video_grid_thw"]).pooler_output[0]
        t, gh, gw = g["video_grid_thw"][0].tolist()
        return z.float().reshape(t, gh // 2, gw // 2, -1)

    sahneler = {"vtest (sabit kamera)": kareler[sabit_fps_indeks(160, 10, 2)],
                "montaj (iki kesme)": mt[sabit_fps_indeks(len(mt), 10, 2)][:32]}
    for ad, v in sahneler.items():
        z = ozellik(v, 2.0)
        t, gh, gw, dd = z.shape
        hav = F.avg_pool2d(z.permute(0, 3, 1, 2), 2, ceil_mode=True)
        cos = F.cosine_similarity(z[1:], z[:-1], dim=-1)          # (t-1, gh, gw)
        esik_c = 0.9
        tut = t * gh * gw - int((cos > esik_c).sum())
        print(f"  {ad}: {t} ızgara x {gh}x{gw} = {t * gh * gw} token; 2x2 havuz -> "
              f"{t * hav.shape[2] * hav.shape[3]} token")
        print(f"     komşu ızgara kosinüs benzerliği: medyan {cos.median():.3f}, %10 {cos.quantile(0.1):.3f}; "
              f"birleştirme (cos > {esik_c}) sonrası {tut} token ({100 * tut / (t * gh * gw):.0f}%)")
        if ad.startswith("vtest"):
            kontrol("2x2 havuz token sayısı t * ceil(9/2) * ceil(12/2)", t * hav.shape[2] * hav.shape[3] == t * 5 * 6)

    # ------------------------------------------------------------------ 4
    baslik("4b. M-RoPE zaman kimliği mutlak zamana hizalı (Qwen2.5-VL)")
    for fs in (1, 2, 4):
        ind = sabit_fps_indeks(80, 10, fs)
        g = girdi_kur(isl, "?", video=kareler[ind], fps=float(fs))
        pos, _ = model.model.get_rope_index(g["input_ids"], g["mm_token_type_ids"],
                                            video_grid_thw=g["video_grid_thw"],
                                            second_per_grid_ts=g["second_per_grid_ts"])
        maske = g["input_ids"][0] == VIDEO_TOKEN_ID
        zt = pos[0, 0, maske].cpu().numpy()
        bas0 = int(zt.min())
        izgara = zt.reshape(int(g["video_grid_thw"][0, 0]), -1)[:, 0] - bas0
        bizim = qwen25_zaman_kimligi(len(izgara), 2.0 / fs, tps)
        sure = izgara / tps
        print(f"  {fs} FPS: {len(ind)} kare, {len(izgara)} ızgara, saniye/ızgara {float(g['second_per_grid_ts'][0]):.1f}, "
              f"zaman kimliği {izgara.tolist()[:6]}{' ...' if len(izgara) > 6 else ''} -> saniye {sure.tolist()[:6]}")
        kontrol(f"{fs} FPS: kimlik = floor(j * tps * 2 / fps) ve kimlik / tps = ızgaranın ilk karesinin zamanı",
                izgara.tolist() == bizim.tolist() and np.allclose(sure, ind[::2] / 10.0))
        son = int(np.where(maske.cpu().numpy())[0].max())
        print(f"     video token'larının en büyük zaman kimliği {int(zt.max())}; vision_end sonrası ilk metin "
              f"konumu {pos[:, 0, son + 2].tolist()}")
    ind = sabit_fps_indeks(80, 10, 2)
    metin = isl.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "?"}]}],
                                    add_generation_prompt=True, tokenize=False)
    o = isl(text=[metin], videos=[kareler[ind]], do_sample_frames=False, cap_pixels_per_frame=False,
            return_tensors="pt")
    yanlis = qwen25_zaman_kimligi(int(o["video_grid_thw"][0, 0]), float(o["second_per_grid_ts"][0]), tps)
    print(f"  metadata verilmezse: saniye/ızgara {float(o['second_per_grid_ts'][0]):.4f} "
          f"(işlemci 24 FPS varsayar), zaman kimliği {yanlis.tolist()}")

    # ------------------------------------------------------------------ 5
    baslik("5. Kısa video soru-cevap: kör, tek kare, k kare")
    klipler = test_seti(kareler, rng)
    kayit = {}
    ayarlar = ["kör", "tek kare"] + [f"k={k}" for k in (2, 4, 8, 16, 32)]
    for ayar in ayarlar:
        dogru = {"sira": 0, "yon": 0, "sayi": 0, "statik": 0}
        cevaplar = []
        for kl in klipler:
            if ayar == "kör":
                g = girdi_kur(isl, kl["soru"])
            elif ayar == "tek kare":
                g = girdi_kur(isl, kl["soru"], goruntu=kl["video"][40])
            else:
                k = int(ayar[2:])
                g = girdi_kur(isl, kl["soru"], video=kl["video"][duzgun_indeks(80, k)], fps=k / 8.0)
            c = harf(uret(model, isl, g, 4))
            cevaplar.append(c)
            dogru[kl["tur"]] += int(c == kl["cevap"])
        kayit[ayar] = dogru
        toplam = sum(dogru.values())
        dag = {h: cevaplar.count(h) for h in "ABCD"}
        print(f"  {ayar:8s}: sıra {dogru['sira']}/8, yön {dogru['yon']}/8, sayı {dogru['sayi']}/8, "
              f"statik {dogru['statik']}/8 | toplam {toplam}/32 = {toplam / 32:.3f} | cevap dağılımı {dag}")
    kor = sum(kayit["kör"].values()) / 32
    zamanli = {t: kayit["k=16"][t] / 8 for t in kayit["k=16"]}
    tek = {t: kayit["tek kare"][t] / 8 for t in kayit["tek kare"]}
    print(f"  zaman payı (k=16 - tek kare): " +
          ", ".join(f"{t} {zamanli[t] - tek[t]:+.3f}" for t in zamanli))
    anahtar = [kl["cevap"] for kl in klipler]
    sabit = max(anahtar.count(h) for h in "ABCD") / 32   # her soruya aynı harfi veren en iyi sabit cevap
    print(f"  en iyi sabit cevap oranı (harf önsel dağılımı) = {sabit:.3f}")
    kontrol("kör taban çizgisi sabit-cevap önselinin +0,05 payı içinde", kor <= sabit + 0.05, f"{kor:.3f}")
    kontrol("statik soru tek kareyle çözülür (>= 7/8)", kayit["tek kare"]["statik"] >= 7)
    kontrol("zaman soruları (sıra + yön) tek karede şans düzeyinde kalır (<= 10/16)",
            kayit["tek kare"]["sira"] + kayit["tek kare"]["yon"] <= 10)
    kontrol("k=16'da sıra + yön doğruluğu tek kareden en az 4 soru yüksek",
            kayit["k=16"]["sira"] + kayit["k=16"]["yon"] >= kayit["tek kare"]["sira"] + kayit["tek kare"]["yon"] + 4)

    # ------------------------------------------------------------------ 6
    baslik("6. Zaman aralığı yerelleştirme (temporal grounding)")
    olaylar = [olay_klibi(kareler, rng) for _ in range(8)]
    miou = {}
    n_ayrisan = 0
    for fs in (1, 2, 4):
        ious = []
        for v, (s, e) in olaylar:
            ind = sabit_fps_indeks(160, 10, fs)
            g = girdi_kur(isl, ZAMAN_SORUSU, video=v[ind], fps=float(fs))
            cevap = uret(model, isl, g, 24)
            tah = aralik_ayikla(cevap)
            if fs == 2:
                n_ayrisan += int(tah is not None)
            ious.append(iou(tah, (s, e)) if tah else 0.0)
            if fs == 2:
                print(f"    gerçek [{s:.1f}, {e:.1f}] s | cevap: {cevap!r} | IoU {ious[-1]:.3f}")
        miou[fs] = float(np.mean(ious))
        print(f"  {fs} FPS ({len(sabit_fps_indeks(160, 10, fs))} kare): mIoU = {miou[fs]:.3f}, "
              f"IoU >= 0.5 oranı {np.mean(np.array(ious) >= 0.5):.3f}")
    # Taban çizgileri: modelsiz sabit tahminler (bütün klip; klibin ortasında 3 s)
    tum = float(np.mean([iou((0.0, 16.0), se) for _, se in olaylar]))
    orta = float(np.mean([iou((6.5, 9.5), se) for _, se in olaylar]))
    print(f"  taban çizgisi: bütün klip [0, 16] mIoU = {tum:.3f}; ortada 3 s [6,5, 9,5] mIoU = {orta:.3f}")
    kontrol("zaman aralığı cevapları ayrıştırılabilir (en az 6/8 klip, 2 FPS)", n_ayrisan >= 6, f"{n_ayrisan}/8")

    # ------------------------------------------------------------------ 7
    baslik("7. Ön doldurma (prefill) gecikmesi ve bellek, kare sayısına göre")
    olcum = []
    for k in (2, 4, 8, 16, 32, 64, 128):
        ind = duzgun_indeks(len(kareler), k)
        g = girdi_kur(isl, "Describe the video.", video=kareler[ind], fps=k / 79.5)
        n_tok = int(g["input_ids"].shape[1])
        ms, tepe = prefill_olc(model, g)
        kv = n_tok * kv_token / 1e9
        olcum.append((k, n_tok, ms, tepe, kv))
        print(f"  k={k:3d}: dizi {n_tok:5d} token, prefill {ms:7.1f} ms, tepe bellek artışı {tepe:.3f} GB, "
              f"KV önbellek (formül) {kv:.3f} GB")
    tok = np.array([o_[1] for o_ in olcum], float)
    ms_ = np.array([o_[2] for o_ in olcum])
    egim = np.polyfit(tok[3:], ms_[3:], 1)[0]
    print(f"  k >= 16 doğrusal uyum: token başına {egim:.3f} ms")
    kontrol("prefill süresi kare sayısıyla artar", all(ms_[i] < ms_[i + 1] for i in range(2, len(ms_) - 1)))
    tepe_guncelle()
    kontrol("tepe ayrılan bellek 6 GB altında", TEPE["ayrilan"] / 1e9 < 6.0, f"{TEPE['ayrilan'] / 1e9:.2f} GB")

    # ------------------------------------------------------------------ 8
    baslik("8. Gözetim videosunda olay arama hattı")
    uzun = kareler.copy()
    olay = (52.0, 57.0)
    for j in range(520, 570):
        kare_ciz(uzun[j], "red", 250, 170)
    pencere = 100   # 10 s
    adaylar, satirlar = [], []
    t0 = time.perf_counter()
    for bas in range(0, len(uzun), pencere):
        parca = uzun[bas:bas + pencere]
        ind = sabit_fps_indeks(len(parca), 10, 1)
        ind = ind[:len(ind) - len(ind) % 2]
        g = girdi_kur(isl, "Is there a red square anywhere in this video? Answer yes or no.",
                      video=parca[ind], fps=1.0)
        c = uret(model, isl, g, 3).lower()
        evet = c.startswith("yes")
        satirlar.append((bas / 10, (bas + len(parca)) / 10, evet))
        print(f"  pencere [{bas / 10:5.1f}, {(bas + len(parca)) / 10:5.1f}] s: {len(ind)} kare -> {c!r}")
        if evet:
            adaylar.append(bas)
    tahminler, dogrudan = [], []
    for bas in adaylar:
        parca = uzun[bas:bas + pencere]
        # (a) modelin doğrudan zaman aralığı cevabı (Bölüm 6'daki gibi)
        ind = sabit_fps_indeks(len(parca), 10, 2)
        g = girdi_kur(isl, ZAMAN_SORUSU, video=parca[ind], fps=2.0)
        c = uret(model, isl, g, 24)
        tah = aralik_ayikla(c)
        if tah:
            dogrudan.append((bas / 10 + tah[0], bas / 10 + tah[1]))
        print(f"  aday [{bas / 10:.1f} s]: doğrudan cevap {c!r} -> küresel {dogrudan[-1] if tah else None}")
        # (b) kare düzeyinde sorgu: her 0,5 s'lik kareye "kırmızı kare var mı?" (geri getirme + kare seçimi)
        evet_t = []
        for j in ind:
            g = girdi_kur(isl, "Is there a red square in this image? Answer yes or no.", goruntu=parca[j])
            if uret(model, isl, g, 3).lower().startswith("yes"):
                evet_t.append(bas / 10 + j / 10)
        if evet_t:
            tahminler.append((min(evet_t), max(evet_t) + 0.5))
        print(f"  aday [{bas / 10:.1f} s]: kare sorgusu: {len(evet_t)}/{len(ind)} kare evet -> aralık "
              f"{tahminler[-1] if evet_t else None}")
    t_hat = time.perf_counter() - t0
    en_iyi = max((iou(t, olay) for t in tahminler), default=0.0)
    iou_dog = max((iou(t, olay) for t in dogrudan), default=0.0)
    print(f"  hat: {len(satirlar)} pencere + {len(adaylar)} aday x kare sorgusu, {t_hat:.1f} s, en iyi IoU {en_iyi:.3f} "
          f"(doğrudan aralık cevabıyla IoU {iou_dog:.3f})")
    t0 = time.perf_counter()
    ind = sabit_fps_indeks(len(uzun), 10, 1)
    ind = ind[:len(ind) - len(ind) % 2]
    g = girdi_kur(isl, ZAMAN_SORUSU, video=uzun[ind], fps=1.0)
    c = uret(model, isl, g, 24)
    tek_tah = aralik_ayikla(c)
    t_tek = time.perf_counter() - t0
    print(f"  tek geçiş: {len(ind)} kare, {int(g['input_ids'].shape[1])} token, cevap {c!r}, "
          f"IoU {iou(tek_tah, olay) if tek_tah else 0.0:.3f}, {t_tek:.1f} s")
    kontrol("olay penceresi [50, 60] s adaylar arasında", 500 in adaylar)
    kontrol("pencere + kare sorgusu hattının IoU'su >= 0.6", en_iyi >= 0.6, f"{en_iyi:.3f}")

    # ------------------------------------------------------------------ şekiller
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ks = [2, 4, 8, 16, 32]
    renkler = {"sira": "#1f77b4", "yon": "#ff7f0e", "sayi": "#2ca02c", "statik": "#9467bd"}
    adlar = {"sira": "sıra", "yon": "yön", "sayi": "sayma", "statik": "statik"}
    for t, r in renkler.items():
        ax[0].plot(ks, [kayit[f"k={k}"][t] / 8 for k in ks], "o-", color=r, label=adlar[t])
        ax[0].scatter([1], [kayit["tek kare"][t] / 8], color=r, marker="s")
    ax[0].axhline(kor, color="#7f7f7f", ls="--", lw=1, label="kör (toplam)")
    ax[0].axhline(0.25, color="#bbbbbb", ls=":", lw=1, label="şans (4 seçenek)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks([1] + ks)
    ax[0].set_xticklabels(["tek\nkare"] + [str(k) for k in ks])
    ax[0].set_xlabel("kare sayısı k (8 s klip)")
    ax[0].set_ylabel("doğruluk (8 soru)")
    ax[0].set_ylim(-0.05, 1.05)
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title("Soru türüne göre doğruluk")
    ax[1].plot(tok, ms_, "o-", color="#1f77b4", label="prefill süresi (ms)")
    ax[1].set_xlabel("dizi uzunluğu (token)")
    ax[1].set_ylabel("ms")
    ax2 = ax[1].twinx()
    ax2.plot(tok, [o_[3] for o_ in olcum], "s--", color="#d62728", label="tepe bellek artışı (GB)")
    ax2.set_ylabel("GB")
    for o_ in olcum:
        ax[1].annotate(f"k={o_[0]}", (o_[1], o_[2]), fontsize=7, xytext=(3, -10), textcoords="offset points")
    ax[1].set_title("Prefill gecikmesi ve bellek")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_dogruluk_gecikme.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 2.6))
    for (a, b, evet) in satirlar:
        ax.barh(1, b - a, left=a, color="#2ca02c" if evet else "#dddddd", edgecolor="white")
    ax.barh(0.4, olay[1] - olay[0], left=olay[0], height=0.3, color="#d62728", label="gerçek olay")
    for t in tahminler:
        ax.barh(0, t[1] - t[0], left=t[0], height=0.3, color="#1f77b4", label="hat tahmini")
    if tek_tah:
        ax.barh(-0.4, tek_tah[1] - tek_tah[0], left=tek_tah[0], height=0.3, color="#ff7f0e", label="tek geçiş tahmini")
    ax.set_yticks([1, 0.4, 0, -0.4])
    ax.set_yticklabels(["pencere evet/hayır", "gerçek", "hat", "tek geçiş"])
    ax.set_xlabel("zaman (s)")
    ax.set_xlim(0, 80)
    ax.set_title("Olay arama: 10 s pencere taraması (yeşil = evet) ve yerelleştirme")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_olay_arama.png", dpi=120)
    plt.close(fig)

    tepe_guncelle()
    print(f"\nToplam süre: {time.time() - t_bas:.0f} s; tepe ayrılan GPU belleği {TEPE['ayrilan'] / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
