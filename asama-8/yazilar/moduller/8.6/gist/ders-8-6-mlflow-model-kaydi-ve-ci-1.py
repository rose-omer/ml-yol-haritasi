"""Ders 0029 — MLflow model kaydı ve CI kalite kapısı.

Bu betik kendi alt klasöründe (asama-8/kod/0029_mlflow_demo/) bir MLflow deposu (SQLite + yapıt
klasörü) kurur, dersin akışını sırayla koşar ve sonunda klasörü siler (--sakla ile kalır).
MLflow arayüzü açılmaz, ağ portu kullanılmaz. GPU kullanılmaz (CPU, tek iş parçacığı).

Bölümler (çıktıda numaralı):
  1  elle örnek: AP/mAP ve kapı kararı (kodla aynı işlev)
  2  veri şeması testi ve birim testleri, duman eğitimi (CI'ın ilk basamağı)
  3  MLflow izleme: run, parametre, metrik (adım adım), yapıt, etiket
  4  model kaydı: imza, girdi örneği, sürümler, takma adlar (champion/challenger), etiketler
  5  gürültü ölçümü: tohum değişimi (mAP) ve ölçüm tekrarı (gecikme); eşik seçimi, yanlış engel oranı
  6  kapı: 4 aday sürüm; geçenin champion olması; CLI ile çıkış kodu (CI kırmızı/yeşil)
  7  takma adla yükleme ve imza zorlaması
  8  GitHub Actions YAML'ının yapı denetimi (0029_github_actions.yml; GitHub'da çalıştırılmadı)

Kapı modu (CI'da çağrılan):
  python 0029_mlflow_kapi.py kapi --model ad --surum N [--promote]
  MLFLOW_TRACKING_URI ortam değişkeni depoyu gösterir. Çıkış kodu 0 = geçti, 1 = kaldı.

Çalıştırma:
  asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0029_mlflow_kapi.py > asama-8\\kod\\cikti\\0029_cikti.txt
"""
import argparse
import math
import os
import shutil
import stat
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DEFAULT_PREDICTION_DEVICE", "cpu")  # pt2 modeli ağırlıkların aygıtında yüklenir
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature

torch.set_num_threads(1)
KOD = Path(__file__).resolve().parent
DEMO = KOD / "0029_mlflow_demo"
CIKTI = KOD / "cikti"
MODEL_ADI = "tesis-sinifla"
SINIF, H = 4, 16
GIRDI = H * H

# ------------------------------------------------------------------ veri
def veri_uret(n, tohum):
    """Sentetik 'kare': sınıfa göre konumu değişen Gauss lekesi + gürültü. (n, 256) float32."""
    rng = np.random.default_rng(tohum)
    y = rng.integers(0, SINIF, n)
    cy, cx = np.mgrid[0:H, 0:H]
    X = np.empty((n, H, H), np.float32)
    merkez = [(4, 4), (4, 11), (11, 4), (11, 11)]
    for i in range(n):
        my, mx = merkez[y[i]]
        my, mx = my + rng.normal(0, 2.0), mx + rng.normal(0, 2.0)
        X[i] = np.exp(-((cy - my) ** 2 + (cx - mx) ** 2) / (2 * 2.0 ** 2)) + rng.normal(0, 0.9, (H, H))
    return X.reshape(n, -1), y.astype(np.int64)


def sema_denetle(X, y):
    """Veri şeması testi: biçim, tür, sonlu değer, etiket aralığı, her sınıf var."""
    hatalar = []
    if X.ndim != 2 or X.shape[1] != GIRDI:
        hatalar.append(f"biçim {X.shape}, beklenen (n, {GIRDI})")
    if X.dtype != np.float32:
        hatalar.append(f"tür {X.dtype}, beklenen float32")
    if not np.isfinite(X).all():
        hatalar.append("NaN ya da sonsuz değer var")
    if y.min() < 0 or y.max() >= SINIF:
        hatalar.append(f"etiket aralığı [{y.min()}, {y.max()}] dışı")
    if len(np.unique(y)) != SINIF:
        hatalar.append("bazı sınıflar hiç yok")
    return hatalar


# ------------------------------------------------------------------ model, eğitim, ölçüt
def model_kur(gizli, katman):
    m, g = [], GIRDI
    for _ in range(katman):
        m += [torch.nn.Linear(g, gizli), torch.nn.ReLU()]
        g = gizli
    return torch.nn.Sequential(*m, torch.nn.Linear(g, SINIF))


def egit(Xe, ye, gizli, katman, epoch, lr, tohum, gunluk=None):
    torch.manual_seed(tohum)
    model = model_kur(gizli, katman)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X, y = torch.from_numpy(Xe), torch.from_numpy(ye)
    g = torch.Generator().manual_seed(tohum)
    for ep in range(epoch):
        perm = torch.randperm(len(X), generator=g)
        top = 0.0
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            kayip = torch.nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); kayip.backward(); opt.step()
            top += kayip.item() * len(idx)
        if gunluk:
            gunluk(ep, top / len(X))
    return model.eval()


def olasilik(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()


def logit(model, X):
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def ap(skor, ilgili):
    """Enterpolasyonsuz AP = (1/P) sum_k P@k * rel_k; eşit skorda kararlı sıra."""
    sira = np.argsort(-skor, kind="stable")
    r = ilgili[sira].astype(float)
    p_k = np.cumsum(r) / np.arange(1, len(r) + 1)
    return float((p_k * r).sum() / r.sum())


def map_(P, y):
    return float(np.mean([ap(P[:, c], y == c) for c in range(P.shape[1])]))


def gecikme_us(model, tekrar=300, blok=1):
    """Batch=1 ileri geçiş süresi (mikrosaniye): ısınma, sonra medyan ve p95."""
    x = torch.randn(1, GIRDI)
    with torch.no_grad():
        for _ in range(50):
            model(x)
        t = []
        for _ in range(tekrar):
            a = time.perf_counter_ns()
            model(x)
            t.append((time.perf_counter_ns() - a) / 1e3)
    t = np.array(t)
    return float(np.median(t)), float(np.percentile(t, 95))


def gecikme_blok(model, blok=30, adet=100):
    """Gürültüye dayanıklı kestirici: 100 çağrının ortalaması (zamanlayıcı titremesi sönümlenir),
    30 blok, blok ortalamalarının medyanı (us/çağrı)."""
    x = torch.randn(1, GIRDI)
    with torch.no_grad():
        for _ in range(50):
            model(x)
        o = []
        for _ in range(blok):
            a = time.perf_counter_ns()
            for _ in range(adet):
                model(x)
            o.append((time.perf_counter_ns() - a) / 1e3 / adet)
    return float(np.median(o))


def gecikme_ikili(m_a, m_b, tur=5):
    """İki modeli A B B A düzeninde dönüşümlü ölç (sürüklenme ve ısınma iki tarafa eşit düşer);
    her model için tur*2 blok kestiriminin medyanı."""
    a, b = [], []
    for _ in range(tur):
        a.append(gecikme_blok(m_a)); b.append(gecikme_blok(m_b))
        b.append(gecikme_blok(m_b)); a.append(gecikme_blok(m_a))
    return float(np.median(a)), float(np.median(b))


# ------------------------------------------------------------------ kapı kuralı (saf işlev)
def kapi(map_champ, lat_champ, map_yeni, lat_yeni, tol_map, tol_lat):
    """Geçer ancak ve ancak mAP düşüşü <= tol_map VE gecikme artışı oranı <= tol_lat."""
    d_map = map_yeni - map_champ
    oran = lat_yeni / lat_champ - 1.0
    gecti = (d_map >= -tol_map) and (oran <= tol_lat)
    return gecti, d_map, oran


TOL_MAP, TOL_LAT = 0.01, 0.25  # Bölüm 5'te seçilir ve doğrulanır; CLI aynı değerleri kullanır.
TEST_TOHUM = 2024


def kapi_cli(model_adi, surum, promote):
    """CI'daki adım: aday sürümü champion ile aynı makinede, aynı test kümesinde karşılaştır."""
    c = MlflowClient()
    try:
        champ = c.get_model_version_by_alias(model_adi, "champion")
    except mlflow.exceptions.MlflowException:
        champ = None
    Xt, yt = veri_uret(1000, TEST_TOHUM)
    aday = mlflow.pytorch.load_model(f"models:/{model_adi}/{surum}")
    map_a = map_(olasilik(aday, Xt), yt)
    if champ is None:
        print(f"kapi: champion yok; ilk sürüm {surum} (mAP {map_a:.4f}) kabul edilir")
        gecti = True
    else:
        eski = mlflow.pytorch.load_model(f"models:/{model_adi}@champion")
        map_c = map_(olasilik(eski, Xt), yt)
        lat_c, lat_a = gecikme_ikili(eski, aday)
        gecti, d_map, oran = kapi(map_c, lat_c, map_a, lat_a, TOL_MAP, TOL_LAT)
        print(f"kapi: champion v{champ.version} mAP {map_c:.4f} gecikme {lat_c:.1f} us | aday v{surum} "
              f"mAP {map_a:.4f} gecikme {lat_a:.1f} us | dmAP {d_map:+.4f} dlat {oran:+.3f} -> "
              f"{'GECTI' if gecti else 'KALDI'}")
    c.set_model_version_tag(model_adi, str(surum), "kapi", "gecti" if gecti else "kaldi")
    if gecti and promote:
        c.set_registered_model_alias(model_adi, "champion", str(surum))
        print(f"kapi: champion -> v{surum}")
    return 0 if gecti else 1


if len(sys.argv) > 1 and sys.argv[1] == "kapi":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("kapi")
    ap_.add_argument("--model", required=True)
    ap_.add_argument("--surum", required=True)
    ap_.add_argument("--promote", action="store_true")
    a = ap_.parse_args()
    sys.exit(kapi_cli(a.model, a.surum, a.promote))


def sil(yol):
    def hata(f, p, e):
        os.chmod(p, stat.S_IWRITE); f(p)
    shutil.rmtree(yol, onerror=hata) if yol.exists() else None


def baslik(s):
    print(f"\n=== {s} ===")


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def main(sakla):
    sil(DEMO); DEMO.mkdir(parents=True)
    CIKTI.mkdir(exist_ok=True)
    uri = "sqlite:///" + (DEMO / "mlflow.db").as_posix()
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, torch {torch.__version__}, "
          f"mlflow {mlflow.__version__}; GPU kullanılmaz, torch iş parçacığı = {torch.get_num_threads()}")

    # ---- 1 elle örnek
    baslik("1  elle örnek: AP, mAP ve kapı kararı")
    pA = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]); yE = np.array([0, 1, 0, 0, 1, 1])
    P = np.stack([pA, 1 - pA], axis=1)
    apA, apB = ap(P[:, 0], yE == 0), ap(P[:, 1], yE == 1)
    print(f"sınıf A: sıra [0 1 2 3 4 5], rel [1 0 1 1 0 0], P@k = 1, 1/2, 2/3, 3/4 -> AP = (1 + 2/3 + 3/4)/3 = {(1+2/3+3/4)/3:.5f}; kod {apA:.5f}")
    print(f"sınıf B: sıra [5 4 3 2 1 0], rel [1 1 0 0 1 0], P@k = 1, 1, 2/3, 1/2, 3/5 -> AP = (1 + 1 + 3/5)/3 = {(1+1+3/5)/3:.5f}; kod {apB:.5f}")
    print(f"mAP = ({apA:.5f} + {apB:.5f})/2 = {map_(P, yE):.5f}")
    print("kapı (varsayım sayıları): champion mAP 0,9210, gecikme 52,0 us; tol_map 0,01; tol_lat 0,25")
    for ad, mm, ll in [("aday-1", 0.9300, 55.0), ("aday-2", 0.9050, 52.0), ("aday-3", 0.9400, 70.0)]:
        g, d, o = kapi(0.9210, 52.0, mm, ll, 0.01, 0.25)
        print(f"  {ad}: mAP {mm:.4f} gecikme {ll:.1f} -> dmAP {d:+.4f} (eşik -0,0100), dlat {o:+.4f} (eşik +0,2500) -> {'GEÇTİ' if g else 'KALDI'}")

    # CI süre bütçesi (varsayım süreleri): ucuz denetim önce, ilk hatada dur
    t = [2.0, 1.0, 20.0]; pf_ = [0.2, 0.1]
    e = t[0] + (1 - pf_[0]) * t[1] + (1 - pf_[0]) * (1 - pf_[1]) * t[2]
    print(f"CI süresi (varsayım): test 2 dk, duman 1 dk, kapı 20 dk; test/duman hata olasılığı 0,2/0,1")
    print(f"  hepsi koşarsa {sum(t):.1f} dk; ilk hatada duran sıra: 2 + 0,8x1 + 0,8x0,9x20 = {e:.1f} dk; tasarruf {sum(t)-e:.1f} dk (%{100*(sum(t)-e)/sum(t):.0f})")

    # ---- 2 testler
    baslik("2  veri şeması testi, birim testi, duman eğitimi")
    Xe, ye = veri_uret(2000, 1)
    Xt, yt = veri_uret(1000, TEST_TOHUM)
    print("şema (iyi veri)  :", sema_denetle(Xe, ye) or "temiz")
    bozuk = Xe.copy(); bozuk[3, 5] = np.nan
    print("şema (NaN)       :", sema_denetle(bozuk, ye))
    print("şema (float64)   :", sema_denetle(Xe.astype(np.float64), ye))
    print("şema (etiket 7)  :", sema_denetle(Xe, np.where(np.arange(len(ye)) == 0, 7, ye)))
    assert abs(map_(P, yE) - (apA + apB) / 2) < 1e-12
    assert abs(ap(np.array([3., 2., 1.]), np.array([1, 1, 0])) - 1.0) < 1e-12      # mükemmel sıra
    rs = np.random.default_rng(0); sk = rs.random(20000)
    rl = rs.random(20000) < 0.25
    print(f"birim testleri: AP(mükemmel) = 1 geçti; rastgele skor AP = {ap(sk, rl):.4f} (beklenen ~ yaygınlık 0,25)")
    t0 = time.time()
    Xs, ys = veri_uret(256, 5)
    kay = []
    ms = egit(Xs, ys, 16, 2, 2, 1e-3, 0, lambda e, k: kay.append(k))
    print(f"duman eğitimi (256 örnek, 2 epoch): kayıp {kay[0]:.4f} -> {kay[1]:.4f}, sonlu: {all(map(math.isfinite, kay))}, "
          f"azaldı: {kay[1] < kay[0]}, çıktı biçimi {tuple(ms(torch.from_numpy(Xs[:3])).shape)}, {time.time()-t0:.2f} s")

    # ---- 3 izleme
    baslik("3  MLflow izleme: run, parametre, metrik, yapıt, etiket")
    mlflow.set_experiment("tesis-sinifla")
    cfg = dict(gizli=32, katman=2, epoch=10, lr=1e-3, tohum=0)
    with mlflow.start_run(run_name="izleme-ornegi") as run:
        mlflow.log_params(cfg)
        mlflow.set_tags({"veri": "sentetik-v1 (dvc md5 yerine tohum 1)", "aşama": "8"})
        model = egit(Xe, ye, cfg["gizli"], cfg["katman"], cfg["epoch"], cfg["lr"], cfg["tohum"],
                     lambda e, k: mlflow.log_metric("egitim_kaybi", k, step=e))
        mlflow.log_metric("test_mAP", map_(olasilik(model, Xt), yt))
        (DEMO / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        mlflow.log_artifact(str(DEMO / "cfg.yaml"))
        rid = run.info.run_id
    c = MlflowClient()
    r = c.get_run(rid)
    gec = c.get_metric_history(rid, "egitim_kaybi")
    print(f"run durumu: {r.info.status}; parametre sayısı {len(r.data.params)}; etiket (kullanıcı) {sorted(k for k in r.data.tags if not k.startswith('mlflow.'))}")
    print(f"metrik geçmişi: {len(gec)} nokta, adım {gec[0].step}..{gec[-1].step}, kayıp {gec[0].value:.4f} -> {gec[-1].value:.4f}; son metrik test_mAP = {r.data.metrics['test_mAP']:.4f}")
    print(f"yapıtlar: {[f.path for f in c.list_artifacts(rid)]}")
    bul = mlflow.search_runs(filter_string="params.gizli = '32' and metrics.test_mAP > 0.5", output_format="list")
    print(f"search_runs(gizli=32, mAP>0.5): {len(bul)} run")

    # ---- 4 kayıt
    baslik("4  model kaydı: sürümler, imza, takma ad, etiket")
    Xb, yb = veri_uret(6000, 11)     # "veri v2": daha çok örnek
    print("şema (veri v2)   :", sema_denetle(Xb, yb) or "temiz")
    adaylar = {  # ad: (gizli, katman, epoch, lr, tohum, büyük veri mi)
        "v1 temel": (32, 2, 10, 1e-3, 0, False),
        "v2 daha çok veri": (32, 2, 10, 1e-3, 0, True),
        "v3 büyük ve yavaş": (512, 6, 12, 1e-3, 0, True),
        "v4 eksik eğitim": (32, 2, 1, 1e-3, 0, False),
    }
    egitilen = {}
    for ad, (g, k, e, lr, ts, buyuk) in adaylar.items():
        Xa, ya = (Xb, yb) if buyuk else (Xe, ye)
        with mlflow.start_run(run_name=ad):
            mlflow.log_params(dict(gizli=g, katman=k, epoch=e, lr=lr, tohum=ts, n_egitim=len(Xa)))
            m = egit(Xa, ya, g, k, e, lr, ts, lambda ep, kk: mlflow.log_metric("egitim_kaybi", kk, step=ep))
            mA = map_(olasilik(m, Xt), yt); lm, lp = gecikme_us(m)
            mlflow.log_metrics({"test_mAP": mA, "gecikme_p50_us": lm, "gecikme_p95_us": lp})
            imza = infer_signature(Xt[:5], logit(m, Xt[:5]))
            bilgi = mlflow.pytorch.log_model(m, name="model", signature=imza, input_example=Xt[:2],
                                             registered_model_name=MODEL_ADI)
            egitilen[ad] = (m, mA, lm, lp)
        print(f"{ad:18s} mAP {mA:.4f}  gecikme p50 {lm:6.1f} us  p95 {lp:6.1f} us  -> kayıt sürümü {bilgi.registered_model_version}")
    vs = c.search_model_versions(f"name='{MODEL_ADI}'")
    print(f"kayıtlı model '{MODEL_ADI}': sürümler {sorted(int(v.version) for v in vs)}")
    mv = c.get_model_version(MODEL_ADI, "1")
    print(f"v1: kaynak run {mv.run_id[:8]}…, durum {mv.status}, takma adlar {mv.aliases}")
    md = mlflow.models.get_model_info(f"models:/{MODEL_ADI}/1")
    print(f"imza girdi : {md.signature.inputs}")
    print(f"imza çıktı : {md.signature.outputs}")
    c.set_registered_model_alias(MODEL_ADI, "champion", "1")
    for v in (2, 3, 4):
        c.set_registered_model_alias(MODEL_ADI, "challenger", str(v))
    c.set_model_version_tag(MODEL_ADI, "1", "veri_surumu", "sentetik-v1")
    print("takma adlar (champion=1; challenger sırayla 2,3,4 → son atama kalır):")
    print("  champion   ->", c.get_model_version_by_alias(MODEL_ADI, "champion").version)
    print("  challenger ->", c.get_model_version_by_alias(MODEL_ADI, "challenger").version,
          "(bir takma ad tek sürümü gösterir; sürüm başına birden çok takma ad olabilir)")
    # kapı CLI için challenger'ı sürümlerden çıkaralım: v2,v3,v4 değerlendirmesi 6'da

    # ---- 5 gürültü
    baslik("5  gürültü: tohum ve ölçüm tekrarı; eşik seçimi")
    TOH = 20
    maps = np.array([map_(olasilik(egit(Xe, ye, 32, 2, 10, 1e-3, s), Xt), yt) for s in range(100, 100 + TOH)])
    sd = maps.std(ddof=1)
    print(f"v1 yapılandırması, {TOH} tohum: mAP ortalama {maps.mean():.4f}, sd {sd:.4f}, min {maps.min():.4f}, maks {maps.max():.4f}")
    ref = egit(Xe, ye, 32, 2, 10, 1e-3, 0)
    ref_map = map_(olasilik(ref, Xt), yt)
    print(f"referans (tohum 0) mAP {ref_map:.4f}; kapının karşılaştırdığı fark Δ = mAP(tohum s) - mAP(tohum 0)")
    delta = maps - ref_map
    sd_delta = math.sqrt(2) * sd
    print("tol_map | ölçülen yanlış engel (Δ < -tol) | kuram Φ(-tol/(√2 sd))")
    for tol in (0.0, 0.002, 0.005, 0.01, 0.02):
        olc = float((delta < -tol).mean())
        print(f"{tol:7.3f} | {olc:6.2f} ({int((delta < -tol).sum())}/{TOH})              | {phi(-tol / sd_delta):.3f}")
    print(f"gerçek gerileme δ için yakalama olasılığı Φ((δ - tol)/(√2 sd)), tol = {TOL_MAP}:")
    for d_ in (0.005, 0.01, 0.02, 0.04):
        print(f"  δ = {d_:.3f}: {phi((d_ - TOL_MAP) / sd_delta):.3f}")
    # gecikme tekrarı: tek çağrı p95 ile blok kestirici karşılaştırması
    p95 = np.array([gecikme_us(ref, 200)[1] for _ in range(15)])
    blk = np.array([gecikme_blok(ref) for _ in range(15)])
    print(f"aynı model, 15 tekrar, tek çağrı p95: medyan {np.median(p95):.1f} us, aralık [{p95.min():.1f}, {p95.max():.1f}], maks/min - 1 = {p95.max()/p95.min()-1:+.3f}")
    print(f"aynı model, 15 tekrar, blok kestirici: medyan {np.median(blk):.1f} us, aralık [{blk.min():.1f}, {blk.max():.1f}], maks/min - 1 = {blk.max()/blk.min()-1:+.3f}")
    ikili = []
    for _ in range(12):
        a_, b_ = gecikme_ikili(ref, ref)
        ikili.append(b_ / a_ - 1)
    ikili = np.array(ikili)
    print(f"aynı model, ikili dönüşümlü ölçüm, 12 deneme: oran-1 aralığı [{ikili.min():+.3f}, {ikili.max():+.3f}]; tol_lat = {TOL_LAT} bunun üstünde mi: {TOL_LAT > np.abs(ikili).max()}")

    # ---- 6 kapı
    baslik("6  kapı: dört aday, champion güncelleme, CLI çıkış kodu")
    sonuc = []
    ortam = dict(os.environ, MLFLOW_TRACKING_URI=uri, MLFLOW_DISABLE_AGENT_HINT="1", PYTHONUTF8="1")
    for v in (2, 3, 4):
        p = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "kapi",
                            "--model", MODEL_ADI, "--surum", str(v), "--promote"],
                           capture_output=True, text=True, env=ortam, encoding="utf-8")
        print(p.stdout.strip()); print(f"  çıkış kodu {p.returncode}")
        sonuc.append((v, p.returncode))
    champ = c.get_model_version_by_alias(MODEL_ADI, "champion").version
    print(f"son durum: champion = v{champ}; etiketler: " +
          ", ".join(f"v{v}: {c.get_model_version(MODEL_ADI, str(v)).tags.get('kapi', '-')}" for v in (1, 2, 3, 4)))
    # tek tuşla geri alma: takma adı eski sürüme
    c.set_registered_model_alias(MODEL_ADI, "champion", "1")
    print("geri alma: champion -> v1 (tek çağrı); şimdi", c.get_model_version_by_alias(MODEL_ADI, "champion").version)
    c.set_registered_model_alias(MODEL_ADI, "champion", str(champ))

    # ---- 7 yükleme
    baslik("7  takma adla yükleme ve imza zorlaması")
    yuk = mlflow.pytorch.load_model(f"models:/{MODEL_ADI}@champion")
    ozdes = np.allclose(olasilik(yuk, Xt[:50]), olasilik(egitilen[[k for k in adaylar if k.startswith(f'v{champ}')][0]][0], Xt[:50]), atol=1e-6)
    print(f"models:/{MODEL_ADI}@champion yüklendi; bellekteki v{champ} ile çıktı aynı: {ozdes}")
    pf = mlflow.pyfunc.load_model(f"models:/{MODEL_ADI}@champion")
    out = pf.predict(Xt[:3])
    sm = torch.softmax(torch.from_numpy(np.asarray(out)), 1).numpy()
    print(f"pyfunc.predict(3x256 float32) -> {np.asarray(out).shape} (ham logit; imza da logit); softmax satır toplamı {sm.sum(axis=1).round(4)}")
    for ad, girdi in [("yanlış sütun sayısı (3x100)", Xt[:3, :100]), ("float64 girdi (3x256)", Xt[:3].astype(np.float64))]:
        try:
            r_ = np.asarray(pf.predict(girdi)); print(f"{ad}: kabul edildi -> {r_.shape}")
        except Exception as e:
            print(f"{ad}: reddedildi -> {type(e).__name__}: {str(e).splitlines()[0][:110]}")

    # ---- 8 YAML
    baslik("8  GitHub Actions YAML yapı denetimi (GitHub'da çalıştırılmadı)")
    yml = yaml.safe_load((KOD / "0029_github_actions.yml").read_text(encoding="utf-8"))
    on = yml.get("on", yml.get(True))
    print(f"tetikleyiciler: {sorted(on)}; pull_request yolları: {on['pull_request'].get('paths')}")
    for ad, j in yml["jobs"].items():
        print(f"iş '{ad}': needs={j.get('needs')}, if={j.get('if')}, adım sayısı {len(j['steps'])}")
        for s in j["steps"]:
            print("   -", s.get("name") or s.get("uses"), "|", (s.get("uses") or s.get("run", "").splitlines()[0])[:70])
    print("izinler:", yml.get("permissions"), "| eşzamanlılık:", yml.get("concurrency"))

    # ---- şekiller
    sekil(ref_map, delta, sd_delta, adaylar, egitilen)
    # ---- temizlik
    if not sakla:
        from mlflow.tracking._model_registry.utils import _get_store as kayit_deposu
        from mlflow.tracking._tracking_service.utils import _get_store as izleme_deposu
        for dep in (izleme_deposu(), kayit_deposu()):
            if hasattr(dep, "engine"):
                dep.engine.dispose()
        sil(DEMO)
        print(f"\ntemizlik: {DEMO.name} silindi: {not DEMO.exists()}")


def sekil(ref_map, delta, sd_delta, adaylar, egitilen):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    tl = np.linspace(0, 0.03, 200)
    ax[0].plot(tl, [phi(-t / sd_delta) for t in tl], label="kuram")
    ax[0].plot(tl, [(delta < -t).mean() for t in tl], drawstyle="steps-post", label="ölçülen (20 tohum)")
    ax[0].set_xlabel("tol_map"); ax[0].set_ylabel("yanlış engel oranı"); ax[0].legend(); ax[0].grid(alpha=.3)
    for ad, (m, mA, lm, lp) in egitilen.items():
        ax[1].scatter(lp, mA); ax[1].annotate(ad.split()[0], (lp, mA), textcoords="offset points", xytext=(5, 4))
    ax[1].set_xscale("log"); ax[1].set_xlabel("p95 gecikme (us, log)"); ax[1].set_ylabel("test mAP"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(CIKTI / "0029_kapi.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main("--sakla" in sys.argv)
