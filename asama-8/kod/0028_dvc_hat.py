"""Ders 0028 — DVC ile veri sürümleme ve yeniden üretilebilir hat.

Bu betik kendi alt klasöründe (asama-8/kod/0028_dvc_demo/) ayrı bir git + DVC deposu kurar,
dersin bütün akışını sırayla çalıştırır ve işi bitince klasörü siler (--sakla ile kalır).
GPU kullanmaz; tek çalıştırma birkaç dakikadır.

Bölümler (çıktıda numaralı):
  1  dvc add: .dvc dosyası, içerik adresli önbellek, md5 doğrulaması
  2  hat (dvc.yaml): ilk repro, ikinci repro (hiçbiri), parametre değişimi, run-cache, erken kesme
  3  veri sürümü 2 (video eklendi), dvc metrics diff, önbellekte yeni nesne sayısı
  4  dvc exp run / dvc exp show
  5  uzak depo: push, önbelleği sil, pull
  6  veri sürümüne geri dön (git checkout + dvc checkout)
  7  önbellek bağlantı türleri (copy, hardlink, symlink, reflink)
  8  tuzaklar: np.savez zaman damgası, bölme kararlılığı, kare düzeyinde sızıntı

Çalıştırma:
  asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0028_dvc_hat.py > asama-8\\kod\\cikti\\0028_cikti.txt
"""
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

KOD = Path(__file__).resolve().parent
DEMO = KOD / "0028_dvc_demo"
ORTAM = dict(os.environ, DVC_NO_ANALYTICS="1", PYTHONUTF8="1", NO_COLOR="1", COLUMNS="150",
             PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])

# ------------------------------------------------------------------ hattın aşama dosyaları
ORTAK_PY = '''\
"""Üç aşamanın ortak yardımcıları (softmax regresyonu, bölme kuralı)."""
import hashlib
import numpy as np
import yaml


def param(bolum):
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)[bolum]


def doğrulamada_mi(video_adi, pay):
    """Bölme kuralı: adın md5'i mod 10 < pay ise doğrulama. Video eklenince eski atamalar değişmez."""
    return int(hashlib.md5(video_adi.encode()).hexdigest(), 16) % 10 < pay


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def egit_softmax(X, y, sinif, lr, epoch, l2):
    n, d = X.shape
    W, b = np.zeros((d, sinif)), np.zeros(sinif)
    kayip = []
    for _ in range(epoch):
        P = softmax(X @ W + b)
        kayip.append(-np.log(P[np.arange(n), y]).mean() + 0.5 * l2 * (W * W).sum())
        G = P.copy()
        G[np.arange(n), y] -= 1.0
        G /= n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b, kayip


def degerlendir(W, b, X, y):
    P = softmax(X @ W + b)
    kayip = float(-np.log(P[np.arange(len(y)), y]).mean())
    dogruluk = float((P.argmax(axis=1) == y).mean())
    return kayip, dogruluk
'''

HAZIRLA_PY = '''\
"""Aşama 1: ham videolardan kare çıkar, videoya göre eğitim/doğrulama böl."""
import json
from pathlib import Path
import numpy as np
from ortak import param, doğrulamada_mi

p = param("hazirla")
cikti = Path("data/hazir")
cikti.mkdir(parents=True, exist_ok=True)
parcalar = {"egit": ([], []), "dogrulama": ([], [])}
videolar = {"egit": [], "dogrulama": []}
for yol in sorted(Path("data/ham").glob("video_*.npy")):
    kareler = np.load(yol)[:: p["kare_adim"]]            # her kare_adim karede bir kare
    sinif = int(yol.stem.split("_")[1]) % 3               # etiket: video numarası mod 3
    taraf = "dogrulama" if doğrulamada_mi(yol.stem, p["dogrulama_pay"]) else "egit"
    parcalar[taraf][0].append(kareler.reshape(len(kareler), -1))
    parcalar[taraf][1].append(np.full(len(kareler), sinif))
    videolar[taraf].append(yol.stem)
for taraf, (xs, ys) in parcalar.items():
    np.save(cikti / f"{taraf}_X.npy", np.concatenate(xs).astype(np.float32))
    np.save(cikti / f"{taraf}_y.npy", np.concatenate(ys).astype(np.int64))
(cikti / "bolme.json").write_text(json.dumps(videolar, indent=1, sort_keys=True), encoding="utf-8")
print(f"hazirla: egit {sum(map(len, parcalar['egit'][1]))} kare, dogrulama {sum(map(len, parcalar['dogrulama'][1]))} kare")
'''

EGIT_PY = r'''"""Aşama 2: softmax regresyonunu eğit; ağırlık ve kayıp eğrisini yaz."""
from pathlib import Path
import numpy as np
from ortak import param, egit_softmax

p = param("egit")
X = np.load("data/hazir/egit_X.npy")
y = np.load("data/hazir/egit_y.npy")
W, b, kayip = egit_softmax(X, y, 3, p["lr"], p["epoch"], p["l2"])
Path("model").mkdir(exist_ok=True)
Path("plots").mkdir(exist_ok=True)
np.save("model/agirlik.npy", np.vstack([W, b[None, :]]).astype(np.float32))
with open("plots/kayip.csv", "w", encoding="utf-8", newline="\n") as f:
    f.write("epoch,kayip\n")
    f.writelines(f"{i},{k:.6f}\n" for i, k in enumerate(kayip))
print(f"egit: lr={p['lr']} epoch={p['epoch']} son kayip {kayip[-1]:.4f}")
'''

DEGERLENDIR_PY = r'''"""Aşama 3: doğrulama kümesinde kayıp ve doğruluk; metrics.json."""
import json
import numpy as np
from ortak import degerlendir

A = np.load("model/agirlik.npy")
W, b = A[:-1], A[-1]
kayip, dogruluk = degerlendir(W, b, np.load("data/hazir/dogrulama_X.npy"), np.load("data/hazir/dogrulama_y.npy"))
tkayip, tdog = degerlendir(W, b, np.load("data/hazir/egit_X.npy"), np.load("data/hazir/egit_y.npy"))
with open("metrics.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump({"dogrulama_dogruluk": round(dogruluk, 4), "dogrulama_kayip": round(kayip, 4),
               "egit_dogruluk": round(tdog, 4)}, f, indent=2)
print(f"degerlendir: dogrulama dogruluk {dogruluk:.4f}")
'''

PARAMS_YAML = """hazirla:
  kare_adim: 5
  dogrulama_pay: 3
egit:
  lr: 0.5
  epoch: 200
  l2: 0.001
"""

DVC_YAML = """stages:
  hazirla:
    cmd: python src/hazirla.py
    deps:
      - src/hazirla.py
      - src/ortak.py
      - data/ham
    params:
      - hazirla.kare_adim
      - hazirla.dogrulama_pay
    outs:
      - data/hazir
  egit:
    cmd: python src/egit.py
    deps:
      - src/egit.py
      - src/ortak.py
      - data/hazir/egit_X.npy
      - data/hazir/egit_y.npy
    params:
      - egit.lr
      - egit.epoch
      - egit.l2
    outs:
      - model/agirlik.npy
    plots:
      - plots/kayip.csv:
          cache: false
  degerlendir:
    cmd: python src/degerlendir.py
    deps:
      - src/degerlendir.py
      - src/ortak.py
      - model/agirlik.npy
      - data/hazir/dogrulama_X.npy
      - data/hazir/dogrulama_y.npy
    metrics:
      - metrics.json:
          cache: false
"""


# ------------------------------------------------------------------ yardımcılar
def yaz(*a):
    print(*a, flush=True)


def bolum(ad):
    yaz(f"\n=== {ad} ===")


def calistir(komut, goster=True, etiket=None, **kw):
    t0 = time.perf_counter()
    r = subprocess.run(komut, cwd=DEMO, env=ORTAM, capture_output=True, text=True, encoding="utf-8", **kw)
    r.sure = time.perf_counter() - t0
    if goster:
        yaz("$ " + etiket)
        cikti = (r.stdout + r.stderr).strip(chr(10))
        if cikti.strip():
            yaz(chr(10).join(s.rstrip() for s in cikti.splitlines()))
    return r


def dvc(*arg, goster=True, **kw):
    return calistir([sys.executable, "-m", "dvc", *arg], goster, "dvc " + " ".join(arg), **kw)


def git(*arg, goster=True):
    return calistir(["git", *arg], goster, "git " + " ".join(arg))


def md5_dosya(yol):
    h = hashlib.md5()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def onbellek_nesneleri():
    kok = DEMO / ".dvc" / "cache" / "files" / "md5"
    dosyalar = [p for p in kok.rglob("*") if p.is_file()] if kok.exists() else []
    return len(dosyalar), sum(p.name.endswith(".dir") for p in dosyalar)


def onbellek_yolu(md5):
    return DEMO / ".dvc" / "cache" / "files" / "md5" / md5[:2] / md5[2:]


def zorla_sil(yol):
    def hata(fn, p, _):
        os.chmod(p, stat.S_IWRITE)
        fn(p)
    if yol.is_dir() and not yol.is_symlink():
        shutil.rmtree(yol, onerror=hata)
    elif yol.exists() or yol.is_symlink():
        os.chmod(yol, stat.S_IWRITE)
        yol.unlink()


def param_ata(anahtar, deger):
    yol = DEMO / "params.yaml"
    metin = yol.read_text(encoding="utf-8")
    yeni = re.sub(rf"(?m)^(\s*{anahtar}:).*$", rf"\g<1> {deger}", metin)
    assert yeni != metin or f"{anahtar}: {deger}" in metin
    yol.write_text(yeni, encoding="utf-8", newline="\n")


def ham_video(rng, no, T=100, H=16):
    """Sentetik 'video': sınıfa (no mod 3) göre yatay konumu değişen Gauss lekesi,
    videoya özgü kayma ve arka plan eğimi, kare gürültüsü."""
    sinif = no % 3
    cy, cx = np.mgrid[0:H, 0:H]
    ofs = rng.normal(0, 1.2, 2)
    egim = rng.normal(0, 0.25)
    bias = rng.normal(0, 0.3)
    kareler = np.empty((T, H, H), dtype=np.float32)
    for t in range(T):
        x0 = [4, 8, 12][sinif] + ofs[0] + 1.5 * np.sin(2 * np.pi * t / 50)
        y0 = 8 + ofs[1] + np.cos(2 * np.pi * t / 50)
        leke = np.exp(-((cx - x0) ** 2 + (cy - y0) ** 2) / (2 * 1.5 ** 2))
        kareler[t] = leke + bias + egim * (cx / H) + rng.normal(0, 0.5, (H, H))
    return kareler


def ham_uret(bas, son):
    (DEMO / "data" / "ham").mkdir(parents=True, exist_ok=True)
    for no in range(bas, son):
        rng = np.random.default_rng(1000 + no)       # video başına sabit tohum
        np.save(DEMO / "data" / "ham" / f"video_{no:03d}.npy", ham_video(rng, no))


def kapi():
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB"],
                       capture_output=True, text=True)
    gb = float(r.stdout.strip().replace(",", "."))
    yaz(f"boş commit: {gb:.1f} GB (kapı: >= 8 GB)")
    if gb < 8:
        sys.exit("bellek kapısı: çalışma durduruldu")
    return gb


# ------------------------------------------------------------------ ana akış
def ana():
    sakla = "--sakla" in sys.argv
    yaz(f"python {sys.version.split()[0]}, numpy {np.__version__}")
    kapi()
    zorla_sil(DEMO)
    DEMO.mkdir()
    yaz("dvc " + dvc("--version", goster=False).stdout.strip() + ", " + git("--version", goster=False).stdout.strip())
    for ad, icerik in (("ortak.py", ORTAK_PY), ("hazirla.py", HAZIRLA_PY), ("egit.py", EGIT_PY),
                       ("degerlendir.py", DEGERLENDIR_PY)):
        (DEMO / "src").mkdir(parents=True, exist_ok=True)
        (DEMO / "src" / ad).write_text(icerik, encoding="utf-8", newline="\n")
    (DEMO / "params.yaml").write_text(PARAMS_YAML, encoding="utf-8", newline="\n")
    (DEMO / "dvc.yaml").write_text(DVC_YAML, encoding="utf-8", newline="\n")
    (DEMO / ".gitignore").write_text("_uzak/\n__pycache__/\n", encoding="utf-8", newline="\n")
    git("init", "-q", "-b", "main", goster=False)
    git("config", "core.autocrlf", "false", goster=False)
    git("config", "user.name", "demo", goster=False)
    git("config", "user.email", "demo@example.invalid", goster=False)
    dvc("init", goster=False)
    dvc("config", "core.analytics", "false", goster=False)
    dvc("config", "core.autostage", "true", goster=False)
    dvc("remote", "add", "-d", "yerel", str(DEMO / "_uzak"), goster=False)

    # ---------------------------------------------------------------- 1
    bolum("1. dvc add: ham video dizini")
    ham_uret(0, 24)
    boyut = sum(p.stat().st_size for p in (DEMO / "data" / "ham").glob("*.npy"))
    yaz(f"data/ham: 24 dosya, {boyut} bayt ({boyut / 1e6:.2f} MB)")
    dvc("add", "data/ham")
    yaz("\n--- data/ham.dvc ---")
    yaz((DEMO / "data" / "ham.dvc").read_text(encoding="utf-8").rstrip())
    md5_dir = re.search(r"md5: (\S+\.dir)", (DEMO / "data" / "ham.dvc").read_text()).group(1)
    yaz(f"önbellek nesneleri: toplam, .dir = {onbellek_nesneleri()}")
    manifest = onbellek_yolu(md5_dir).read_bytes()
    kayitlar = json.loads(manifest)
    yaz(f"manifest: {len(kayitlar)} kayıt, ilk kayıt {kayitlar[0]}")
    yaz(f"md5(manifest baytları) = {hashlib.md5(manifest).hexdigest()} ; .dvc'deki = {md5_dir[:-4]}")
    tamam = sum(md5_dosya(DEMO / "data" / "ham" / k["relpath"]) == k["md5"] and onbellek_yolu(k["md5"]).is_file()
                for k in kayitlar)
    yaz(f"dosya md5'i = manifest md5'i ve önbellekte var: {tamam}/{len(kayitlar)}")
    yaz("manifest girişleri relpath'e göre sıralı mı: "
        f"{[k['relpath'] for k in kayitlar] == sorted(k['relpath'] for k in kayitlar)}")

    yaz("\n--- elle örnek için küçük dizin: data/mini (iki küçük dosya) ---")
    (DEMO / "data" / "mini").mkdir()
    (DEMO / "data" / "mini" / "a.txt").write_bytes(b"merhaba\n")
    (DEMO / "data" / "mini" / "b.txt").write_bytes(b"dunya\n")
    dvc("add", "data/mini", goster=False)
    yaz(f"md5(a.txt) = {hashlib.md5(b'merhaba' + bytes([10])).hexdigest()}")
    yaz(f"md5(b.txt) = {hashlib.md5(b'dunya' + bytes([10])).hexdigest()}")
    md5_mini = re.search(r"md5: (\S+\.dir)", (DEMO / "data" / "mini.dvc").read_text()).group(1)
    mm = onbellek_yolu(md5_mini).read_bytes()
    yaz(f"manifest baytları: {mm.decode()}")
    yaz(f"md5(manifest) = {hashlib.md5(mm).hexdigest()} ; .dvc'deki dizin özeti = {md5_mini}")
    yaz(f"önbellek yolu: .dvc/cache/files/md5/{md5_mini[:2]}/{md5_mini[2:]}")
    dvc("remove", "data/mini.dvc", goster=False)
    zorla_sil(DEMO / "data" / "mini")

    # ---------------------------------------------------------------- 2
    bolum("2. Hat: dvc repro")
    git("add", "-A", goster=False)
    git("commit", "-q", "-m", "ham veri v1 ve hat tanimi", goster=False)
    dvc("repro")
    yaz("\n--- ikinci repro (hiçbir şey değişmedi) ---")
    dvc("repro")
    dvc("status")
    yaz("\n--- dvc dag ---")
    dvc("dag")
    yaz("\n--- dvc.lock (egit aşaması) ---")
    lock = (DEMO / "dvc.lock").read_text(encoding="utf-8")
    bas = lock.index("  egit:")
    son = re.search(r"(?m)^  \S", lock[bas + 3:])
    yaz(lock[bas:bas + 3 + son.start()].rstrip() if son else lock[bas:].rstrip())
    dvc("metrics", "show")
    git("add", "-A", goster=False)
    git("commit", "-q", "-m", "hat v1 sonuclari", goster=False)
    git("tag", "v1", goster=False)
    dvc("push")
    ilk_metrik = json.loads((DEMO / "metrics.json").read_text())

    yaz("\n--- egit.lr 0,5 -> 0,2: yalnız egit ve degerlendir koşmalı ---")
    param_ata("lr", "0.2")
    dvc("repro")
    yaz("\n--- egit.lr geri 0,5: run-cache durumu ---")
    param_ata("lr", "0.5")
    dvc("repro")
    yaz("\n--- hazirla.kare_adim 5 -> 4: üç aşama da koşmalı ---")
    param_ata("kare_adim", "4")
    dvc("repro")
    param_ata("kare_adim", "5")
    dvc("repro", goster=False)
    yaz("(kare_adim geri 5; repro çalıştırıldı)")
    yaz("\n--- erken kesme: hazirla.py'ye yalnız yorum satırı eklendi ---")
    yol = DEMO / "src" / "hazirla.py"
    yol.write_text(yol.read_text(encoding="utf-8").replace('"""Aşama 1:', '"""(not eklendi) Aşama 1:'),
                   encoding="utf-8", newline="\n")
    dvc("repro")
    git("add", "-A", goster=False)
    git("commit", "-q", "-m", "hazirla.py yorum", goster=False)

    # ---------------------------------------------------------------- 3
    bolum("3. Veri sürümü 2: dört video eklendi")
    once = onbellek_nesneleri()
    ham_uret(24, 28)
    dvc("add", "data/ham")
    sonra = onbellek_nesneleri()
    yaz(f"önbellek nesneleri önce {once}, sonra {sonra}; yeni nesne {sonra[0] - once[0]} (4 video + 1 manifest)")
    yaz("--- v1 ve v2 manifestlerinin birleşimi: kopya ile içerik adresli saklama ---")
    tum, tekil = [], {}
    for d in (git("show", "v1:data/ham.dvc", goster=False).stdout, (DEMO / "data" / "ham.dvc").read_text()):
        for k in json.loads(onbellek_yolu(re.search(r"md5: (\S+)\.dir", d).group(1) + ".dir").read_bytes()):
            tum.append(k["md5"])
            tekil[k["md5"]] = onbellek_yolu(k["md5"]).stat().st_size
    yaz(f"kayıt toplamı {len(tum)} (v1 + v2), tekil dosya {len(tekil)}; "
        f"her sürümü ayrı kopyalasaydık {sum(tekil[m] for m in tum)} bayt, içerik adresli {sum(tekil.values())} bayt "
        f"(oran {sum(tekil[m] for m in tum) / sum(tekil.values()):.3f}); iki manifest ayrıca")
    dvc("repro")
    git("add", "-A", goster=False)
    git("commit", "-q", "-m", "veri v2: 4 video eklendi, hat yeniden kosuldu", goster=False)
    git("tag", "v2", goster=False)
    dvc("push")
    dvc("metrics", "diff", "v1", "v2")
    yaz("\n--- veri sürümü ile model sürümünün bağı: etiket başına dvc.lock'tan okunan özetler ---")
    for etiket in ("v1", "v2"):
        d = git("show", f"{etiket}:data/ham.dvc", goster=False).stdout
        L = git("show", f"{etiket}:dvc.lock", goster=False).stdout
        veri = re.search(r"md5: (\S+\.dir)", d).group(1)
        model = re.search(r"path: model/agirlik\.npy\s+hash: md5\s+md5: (\S+)", L).group(1)
        yaz(f"{etiket}: veri {veri[:12]}.dir  model {model[:12]}")

    # ---------------------------------------------------------------- 4
    bolum("4. Deneyler: dvc exp run, dvc exp show")
    dvc("exp", "run", "-n", "lr_dusuk", "-S", "egit.lr=0.05")
    dvc("exp", "run", "-n", "lr_yuksek", "-S", "egit.lr=2.0")
    dvc("exp", "show", "--no-pager", "--only-changed", "--drop", "Created")
    git("checkout", "--", ".", goster=False)
    dvc("checkout", goster=False)
    git("status", "--short")

    # ---------------------------------------------------------------- 5
    bolum("5. Uzak depo: önbelleği sil, pull")
    dvc("remote", "list")
    uzak = [p for p in (DEMO / "_uzak").rglob("*") if p.is_file()]
    yaz(f"uzak depodaki nesne sayısı: {len(uzak)}; önbellekteki: {onbellek_nesneleri()[0]}")
    for yol in (DEMO / ".dvc" / "cache", DEMO / "data" / "ham", DEMO / "data" / "hazir", DEMO / "model"):
        zorla_sil(yol)
    yaz("önbellek ve çalışma alanındaki veri/model silindi")
    dvc("status")
    dvc("pull")
    dvc("status")
    yaz(f"pull sonrası: data/ham'da {len(list((DEMO / 'data' / 'ham').glob('*.npy')))} video; "
        f"önbellek nesneleri {onbellek_nesneleri()}")

    # ---------------------------------------------------------------- 6
    bolum("6. Eski veri sürümüne dön: git checkout v1 + dvc checkout")
    git("checkout", "-q", "v1", goster=False)
    dvc("checkout")
    yaz("(yerel önbellekte v1 hat çıktıları yok; uzak depodan çekilir)")
    dvc("pull")
    yaz(f"v1: data/ham'da {len(list((DEMO / 'data' / 'ham').glob('*.npy')))} video; "
        f"metrics.json = {json.loads((DEMO / 'metrics.json').read_text())}")
    yaz(f"v1 etiketindeki ilk çalıştırma metriği: {ilk_metrik}")
    git("checkout", "-q", "main", goster=False)
    dvc("checkout")
    yaz(f"main: data/ham'da {len(list((DEMO / 'data' / 'ham').glob('*.npy')))} video; "
        f"metrics.json = {json.loads((DEMO / 'metrics.json').read_text())}")

    # ---------------------------------------------------------------- 7
    bolum("7. Önbellek bağlantı türleri (128 MiB tek dosya)")
    boyut_mib = 128
    buyuk = DEMO / "data" / "buyuk.bin"
    rng = np.random.default_rng(0)
    with open(buyuk, "wb") as f:
        for _ in range(boyut_mib):
            f.write(rng.bytes(1 << 20))
    r = dvc("add", "data/buyuk.bin", goster=False)
    yaz(f"dvc add (md5 hesabı + önbelleğe kopya): {r.sure:.2f} s")
    for tur in ("copy", "hardlink", "symlink", "reflink"):
        dvc("config", "cache.type", "copy", goster=False)
        dvc("checkout", "--relink", "--force", "data/buyuk.bin", goster=False)    # her turdan önce temiz başla
        dvc("config", "cache.type", tur, goster=False)
        r = dvc("checkout", "--relink", "--force", "-v", "data/buyuk.bin", goster=False)
        var = os.path.lexists(buyuk)
        yaz(f"cache.type={tur:9s} çıkış={r.returncode:3d} süre={r.sure:5.2f} s  dosya var={var!s:5}  "
            f"sembolik={buyuk.is_symlink()!s:5}  bağ sayısı={os.stat(buyuk).st_nlink if buyuk.exists() else '-'}")
        if r.returncode:
            satir = [l for l in (r.stdout + r.stderr).splitlines()
                     if l.startswith("OSError:") and "no more link types" not in l]
            yaz("   neden: " + (satir[0].split("'")[0].strip() if satir else "(ayrıntı bulunamadı)"))
    dvc("config", "cache.type", "copy", goster=False)
    dvc("checkout", "--relink", "--force", "data/buyuk.bin", goster=False)
    dvc("config", "cache.type", "hardlink", goster=False)
    dvc("checkout", "--relink", "--force", "data/buyuk.bin", goster=False)
    md5_buyuk = re.search(r"md5: (\S+)", (DEMO / "data" / "buyuk.bin.dvc").read_text()).group(1)
    try:
        with open(buyuk, "r+b") as f:
            f.write(b"\x00")
        yaz("hardlink: çalışma alanı dosyasına bir bayt yazıldı")
    except OSError as e:
        yaz(f"hardlink: yazma reddedildi ({type(e).__name__})")
    yaz(f"önbellek nesnesinin md5'i adıyla aynı mı: {md5_dosya(onbellek_yolu(md5_buyuk)) == md5_buyuk}")
    dvc("config", "--unset", "cache.type", goster=False)
    zorla_sil(buyuk)

    # ---------------------------------------------------------------- 8
    bolum("8. Tuzaklar")
    yaz("--- aynı içerik, iki yazım, 2 s arayla: dosya özeti aynı mı ---")
    import gzip
    ornek = np.arange(1000, dtype=np.float32)

    def gz(yol, mtime):
        with gzip.GzipFile(yol, "wb", mtime=mtime) as f:
            f.write(ornek.tobytes())
    yazicilar = {
        "np.save": lambda y: np.save(open(y, "wb"), ornek),
        "np.savez": lambda y: np.savez(open(y, "wb"), a=ornek),
        "gzip (mtime=şimdi)": lambda y: gz(y, None),
        "gzip (mtime=0)": lambda y: gz(y, 0),
    }
    for ad, kaydet in yazicilar.items():
        m = []
        for i in range(2):
            y = DEMO / f"deneme_{list(yazicilar).index(ad)}.bin"      # iki yazımda aynı ad (gzip başlığı adı da saklar)
            kaydet(str(y))
            m.append(md5_dosya(y))
            if i == 0:
                time.sleep(2.1)
        yaz(f"{ad:19s}: {m[0][:10]} / {m[1][:10]}  aynı mı: {m[0] == m[1]}")
    yaz("\n--- bölme kararlılığı: 24 videoya 4 video eklenince eski videoların kaç tanesinin tarafı değişti ---")
    ad24 = [f"video_{i:03d}" for i in range(24)]
    ad28 = [f"video_{i:03d}" for i in range(28)]

    def permutasyon_bolme(adlar, tohum=0, oran=0.3):
        s = np.random.default_rng(tohum).permutation(len(adlar))
        k = round(oran * len(adlar))
        return {adlar[i]: (j < k) for j, i in enumerate(s)}

    def hash_bolme(adlar):
        return {a: int(hashlib.md5(a.encode()).hexdigest(), 16) % 10 < 3 for a in adlar}
    for ad, fn in (("permütasyon (tohum 0)", permutasyon_bolme), ("md5(ad) mod 10", hash_bolme)):
        e, y = fn(ad24), fn(ad28)
        degisen = sum(e[a] != y[a] for a in ad24)
        yaz(f"{ad:22s}: doğrulamada {sum(e.values())} -> {sum(y.values())} video; eski 24'ten tarafı değişen: {degisen}")

    yaz("\n--- kare düzeyinde sızıntı: aynı model, iki bölme (28 video, her kare) ---")
    sys.path.insert(0, str(DEMO / "src"))
    import ortak
    X, y_, vid = [], [], []
    for no in range(28):
        k = np.load(DEMO / "data" / "ham" / f"video_{no:03d}.npy") if (DEMO / "data" / "ham").exists() else None
        X.append(k.reshape(len(k), -1)); y_.append(np.full(len(k), no % 3)); vid.append(np.full(len(k), no))
    X, y_, vid = np.concatenate(X), np.concatenate(y_), np.concatenate(vid)
    val_video = np.array([hash_bolme([f"video_{v:03d}" for v in range(28)])[f"video_{v:03d}"] for v in range(28)])
    for ad, val in (("video düzeyi (md5)", val_video[vid]),
                    ("kare düzeyi (rastgele %30)", np.random.default_rng(1).random(len(y_)) < 0.3)):
        W, b, _ = ortak.egit_softmax(X[~val], y_[~val], 3, 0.5, 200, 0.001)
        _, d = ortak.degerlendir(W, b, X[val], y_[val])
        yaz(f"{ad:28s}: eğitim {int((~val).sum())} kare, doğrulama {int(val.sum())} kare, doğrulama doğruluğu {d:.4f}")

    yaz("\n--- çarpışma olasılığı üst sınırı (doğum günü sınırı): p <= n^2 / 2^(b+1), b = 128 ---")
    for n in (1e6, 1e9):
        yaz(f"n = {n:.0e}: p <= {n * n / 2.0 ** 129:.3e}")

    # ---------------------------------------------------------------- 9
    bolum("9. Elle örnek doğrulaması: kirli küme ve süre (süreler varsayımdır, ölçülmedi)")
    sure = {"hazirla": 40, "egit": 12, "degerlendir": 2}                     # dakika, varsayım
    alt = {"hazirla": ["egit", "degerlendir"], "egit": ["degerlendir"], "degerlendir": []}
    # senaryo: (doğrudan kirlenen aşamalar, çıktısı değişen aşamalar)
    senaryolar = {
        "değişiklik yok": (set(), set()),
        "egit.lr değişti": ({"egit"}, {"egit", "degerlendir"}),
        "hazirla.kare_adim değişti": ({"hazirla"}, {"hazirla", "egit", "degerlendir"}),
        "hazirla.py'ye yorum (çıktı aynı)": ({"hazirla"}, set()),
    }
    for ad, (dogrudan, cikti_degisen) in senaryolar.items():
        kirli, kuyruk = set(), list(dogrudan)
        while kuyruk:
            a = kuyruk.pop()
            if a in kirli:
                continue
            kirli.add(a)
            if a in cikti_degisen:                                           # çıktı değiştiyse alt aşamalar kirlenir
                kuyruk.extend(alt[a])
        t = sum(sure[a] for a in kirli)
        yaz(f"{ad:34s}: koşan {sorted(kirli)!s:42s} {t:3d} dk  (hep baştan: {sum(sure.values())} dk)")
    yaz(f"hızlanma, egit.lr durumu: {sum(sure.values()) / (sure['egit'] + sure['degerlendir']):.2f}x")

    yaz("")
    yaz("--- deney farkı ne kadar büyük: kareler bağımsız olsaydı standart hata ---")
    p0, n0 = 0.7115, 260                         # v2 tabanı: doğrulama doğruluğu ve kare sayısı (Bölüm 3)
    se = (p0 * (1 - p0) / n0) ** 0.5
    yaz(f"SE = sqrt(p(1-p)/n) = {se:.4f}; lr=0.05 ile taban arasındaki fark {0.7346 - 0.7115:.4f} = {(0.7346 - 0.7115) / se:.2f} SE")
    yaz("--- hash bölmesinin küçük n'de sapması: 24 video, hedef oran 0,3 ---")
    bek, sd = 24 * 0.3, (24 * 0.3 * 0.7) ** 0.5
    yaz(f"beklenen {bek:.1f} video, sd {sd:.3f}; gözlenen 12 video = {(12 - bek) / sd:.2f} sd")

    # ---------------------------------------------------------------- temizlik
    if sakla:
        yaz("\n--sakla: demo klasörü bırakıldı")
    else:
        sys.path.remove(str(DEMO / "src"))
        zorla_sil(DEMO)
        yaz(f"\ntemizlik: {DEMO.name} silindi: {not DEMO.exists()}")


if __name__ == "__main__":
    ana()
