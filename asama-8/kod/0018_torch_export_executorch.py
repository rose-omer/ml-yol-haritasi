"""Ders 0018 — torch.export, AOTInductor ve ExecuTorch: MobileNetV3-small'ı yakala, paketle, uç cihaz biçimine çevir.

Aşamalar (--asama):
  elle      : elle örneklerin sayıları (simgesel şekil cebiri, torch.cond, parametre ve bayt hesabı)
  yakala    : torch.export (ExportedProgram), Core ATen, dinamik batch (Dim), koruma ve veri bağımlılığı hataları
  ayrisma   : Core ATen ayrışması (Hardswish, Hardsigmoid, BatchNorm), operatör sayıları
  aoti      : AOTInductor .pt2 paketi (CPU; MSVC gerekir), ayrı süreçte yükleme, doğrulama, gecikme
  aoti_yukle: (iç aşama) aoti tarafından ayrı süreç olarak çağrılır; yalnız torch içe aktarır
  executorch: to_edge / to_executorch, XNNPACK temsilcisi, .pte, ExecuTorch Python çalışma zamanı ile doğrulama
  pt2e      : PT2E INT8 nicemleme (XNNPACKQuantizer) ve INT8 .pte
  sekil     : PNG şekilleri

Model: torchvision mobilenet_v3_small, RASTGELE başlatılmış (tohum 0; ImageNet ağırlığı yok). Bu derste
doğruluk değil, biçim dönüşümünün sayısal sadakati ölçülür (aynı girdide çıktı farkı, SQNR, boyut, gecikme).

Çalıştırma (cwd = asama-8; AOTI için MSVC ortamı gerekir, betik vcvars64.bat'ı kendisi arar):
  PY=.venv-gpu/Scripts/python.exe
  for a in elle yakala ayrisma aoti executorch pt2e sekil; do $PY -X utf8 kod/0018_torch_export_executorch.py --asama $a >> kod/cikti/0018_cikti.txt; done
Bu ders GPU kullanmaz (AOTI ve ExecuTorch CPU; Windows'ta triton yok).
"""
import argparse
import contextlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
# flatc (ExecuTorch seri hale getirici) venv Scripts klasöründedir
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import torch
import torch._inductor

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
TMP = CIKTI / "tmp0018"
TMP.mkdir(parents=True, exist_ok=True)
SONUC = TMP / "sonuc.json"
PT2 = TMP / "mobilenet.pt2"
PTE_PORT = TMP / "mobilenet_tasinabilir.pte"
PTE_XNN = TMP / "mobilenet_xnnpack.pte"
PTE_INT8 = TMP / "mobilenet_int8.pte"
GIRDI = TMP / "girdi.pt"
REF = TMP / "ref.pt"
VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
SEED = 0
BMAX = 64


def sonuc_oku():
    return json.loads(SONUC.read_text(encoding="utf-8")) if SONUC.exists() else {}


def sonuc_yaz(**kv):
    d = sonuc_oku()
    d.update(kv)
    SONUC.write_text(json.dumps(d, indent=1), encoding="utf-8")


def mb(yol):
    return os.path.getsize(yol) / 2**20


def model():
    """MobileNetV3-small, tohum 0, eval. Sınıflandırıcı std=0,1; BN istatistikleri rastgele girdiyle ısıtılır."""
    import torchvision
    torch.manual_seed(SEED)
    m = torchvision.models.mobilenet_v3_small(weights=None)
    last = m.classifier[-1]
    torch.nn.init.normal_(last.weight, 0.0, 0.1)
    # Rastgele başlatılmış ağda etkinlikler 50 katmanda sönümlenir (çıktı ~1e-8). BN istatistikleri rastgele
    # girdiyle ısıtılır (birikimli ortalama), böylece eval çıktısı O(1) olur.
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    with torch.no_grad():
        for i in range(8):
            m(girdi(8, 1000 + i))
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.momentum = 0.01
    return m.eval()


def girdi(b=1, tohum=1):
    g = torch.Generator().manual_seed(tohum)
    return torch.randn(b, 3, 224, 224, generator=g)


def olc(f, n=200, isinma=20):
    """Gecikme (ms): (p50, p95)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(n):
        a = time.perf_counter()
        f()
        t.append((time.perf_counter() - a) * 1e3)
    t.sort()
    return statistics.median(t), t[int(0.95 * n) - 1]


def sqnr(ref, y):
    ref, y = ref.double(), y.double()
    return float(10 * torch.log10((ref ** 2).sum() / ((ref - y) ** 2).sum()))


def hata_ozeti(e, n=3):
    """Hata iletisinin ilk anlamlı satırları."""
    s = [re.sub(r" For more information.*$", "", l.strip()) for l in str(e).splitlines() if l.strip() and not l.strip().startswith("For ")]
    return " | ".join(s[:n])


def vc_ortami():
    """cl.exe yoksa vcvars64.bat ortamını bu sürece al (Windows)."""
    import shutil
    if shutil.which("cl") or not os.path.exists(VCVARS):
        return
    out = subprocess.run(f'cmd /c ""{VCVARS}" >nul 2>&1 && set"', capture_output=True, text=True, shell=True).stdout
    for satir in out.splitlines():
        if "=" in satir:
            k, v = satir.split("=", 1)
            os.environ[k] = v


def op_say(ep):
    return Counter(n.target.__name__ if str(n.target).startswith("<EdgeOpOverload") else str(n.target) for n in ep.graph.nodes if n.op == "call_function")


# =============================================================== elle
def asama_elle():
    from torch.export import Dim
    print("=== ELLE 1: simgesel şekil cebiri (iki girdiyi birleştir) ===")

    class Birlestir(torch.nn.Module):
        def forward(self, x, y):
            return torch.cat([x, y], 0)

    a, b = Dim("a", min=1, max=8), Dim("b", min=1, max=8)
    x, y = torch.randn(3, 4), torch.randn(5, 4)
    ep = torch.export.export(Birlestir(), (x, y), dynamic_shapes=({0: a}, {0: b}))
    for n in ep.graph.nodes:
        if n.op == "placeholder" or (n.op == "call_function" and "cat" in str(n.target)):
            print(f"  {n.name:12s} {str(n.meta['val'].shape)}")
    print("  aralıklar:", {str(k): (int(v.lower), int(v.upper)) for k, v in ep.range_constraints.items()})
    cikis = [n for n in ep.graph.nodes if n.op == "output"][0].args[0][0].meta["val"].shape[0]
    print(f"  çıktı satırı = {cikis}; beklenen en küçük 1+1=2, en büyük 8+8=16")
    print(f"  örnek çalıştırma: x(3,4), y(5,4) -> {tuple(ep.module()(x, y).shape)}   x(1,4), y(8,4) -> {tuple(ep.module()(x[:1], y.new_zeros(8, 4)).shape)}")
    try:
        ep.module()(torch.randn(9, 4), y)
    except Exception as e:
        print("  a=9 (aralık dışı):", hata_ozeti(e, 1))

    print("\n=== ELLE 2: veri bağımlı dal -> torch.cond ===")

    class Dal(torch.nn.Module):
        def forward(self, x):
            return torch.cond(x.sum() > 0, lambda x: x.sin(), lambda x: x.cos(), (x,))

    ep = torch.export.export(Dal(), (torch.tensor([1.0, 2.0, -0.5]),))
    for v in ([1.0, 2.0, -0.5], [-1.0, -2.0, 0.5]):
        t = torch.tensor(v)
        print(f"  x={v}  toplam={float(t.sum()):.1f}  dal={'sin' if t.sum() > 0 else 'cos'}  çıktı={[round(float(c), 6) for c in ep.module()(t)]}")
    print("  elle: sin(1)=0,841471  sin(2)=0,909297  sin(-0,5)=-0,479426 ; cos(-1)=0,540302  cos(-2)=-0,416147  cos(0,5)=0,877583")
    print("  cond düğümü:", [str(n.target) for n in ep.graph.nodes if "cond" in str(n.target)])

    print("\n=== ELLE 3: parametre sayısı, FP32 ve INT8 bayt tahmini ===")
    m = model()
    toplam = sum(p.numel() for p in m.parameters())
    agirlik = sum(mod.weight.numel() for mod in m.modules() if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)))
    kanal = sum(mod.weight.shape[0] for mod in m.modules() if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)))
    bn = sum(p.numel() for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm2d) for p in mod.parameters())
    sapma = sum(mod.bias.numel() for mod in m.modules() if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)) and mod.bias is not None)
    print(f"  toplam parametre N = {toplam}  (conv+doğrusal ağırlığı {agirlik}, BN (gama, beta) {bn}, sapma {sapma})")
    print(f"  FP32 bayt = 4N = {4 * toplam}  ({4 * toplam / 2**20:.3f} MiB); BN ortalama/varyans tamponları ayrıca")
    tampon = sum(b.numel() for n_, b in m.named_buffers() if "running" in n_)
    print(f"  BN tamponları (running_mean+running_var) = {tampon} sayı = {4 * tampon} bayt")
    print(f"  FP32 durum bayt = 4(N+tampon) = {4 * (toplam + tampon)}")
    print(f"  INT8 kaba tahmin (BN katlanır): ağırlık {agirlik} B + kanal başına FP32 ölçek 4x{kanal}={4 * kanal} B + sapma 4x{sapma}={4 * sapma} B = {agirlik + 4 * kanal + 4 * sapma} B")
    sonuc_yaz(N=toplam, agirlik=agirlik, kanal=kanal, sapma=sapma, tampon=tampon)


# =============================================================== yakala
def asama_yakala():
    from torch.export import Dim
    print(f"torch {torch.__version__}")
    m = model()
    x = girdi(1)
    print("=== torch.export: tam graf yakalama ===")
    t = time.perf_counter()
    ep = torch.export.export(m, (x,))
    print(f"export süresi {time.perf_counter() - t:.2f} s")
    c = op_say(ep)
    print(f"ExportedProgram (eğitim IR'si): {sum(c.values())} işlem düğümü, {len(c)} ayrı operatör")
    for k, v in c.most_common(6):
        print(f"  {v:4d}  {k}")
    print("  parametre+tampon girdisi:", len(ep.graph_signature.input_specs) - 1, "; kullanıcı girdisi: 1")
    print("  çıktı farkı ep.module() - eager (maks mutlak):", f"{float((ep.module()(x) - m(x)).abs().max()):.3e}")

    print("\n=== run_decompositions: Core ATen ===")
    ep2 = ep.run_decompositions()
    c2 = op_say(ep2)
    print(f"Core ATen: {sum(c2.values())} düğüm, {len(c2)} ayrı operatör")
    for k, v in c2.most_common():
        print(f"  {v:4d}  {k}")
    cekirdek, degil = 0, []
    for n in ep2.graph.nodes:
        if n.op == "call_function" and hasattr(n.target, "tags"):
            if torch.Tag.core in n.target.tags:
                cekirdek += 1
            else:
                degil.append(str(n.target))
    print(f"torch.Tag.core etiketli düğüm: {cekirdek}; etiketsiz: {len(degil)} {sorted(set(degil))}")
    print("  çıktı farkı (ayrışmış) :", f"{float((ep2.module()(x) - m(x)).abs().max()):.3e}")

    print("\n=== dinamik batch (Dim) ===")
    try:
        torch.export.export(m, (x,), dynamic_shapes=({0: Dim("batch", min=1, max=BMAX)},))
    except Exception as e:
        print("HATA (örnek batch=1, Dim işaretli):", hata_ozeti(e, 3))
    ep3 = torch.export.export(m, (girdi(2),), dynamic_shapes=({0: Dim("batch", min=1, max=BMAX)},))
    print("aralık kısıtı:", {str(k): (int(v.lower), int(v.upper)) for k, v in ep3.range_constraints.items()})
    for b in (1, 2, 8, 64):
        xb = girdi(b, 5)
        print(f"  batch={b:2d}: çıktı {tuple(ep3.module()(xb).shape)}  fark {float((ep3.module()(xb) - m(xb)).abs().max()):.3e}")
    try:
        ep3.module()(girdi(65))
    except Exception as e:
        print("  batch=65:", hata_ozeti(e, 1))

    print("\n=== koruma (guard) ve veri bağımlılığı hataları ===")

    class Kosul(torch.nn.Module):
        def forward(self, x):
            return x * 2 if x.shape[0] > 4 else x + 1

    try:
        torch.export.export(Kosul(), (torch.randn(8, 3),), dynamic_shapes=({0: Dim("b", min=1, max=BMAX)},))
    except Exception as e:
        print("şekil koşulu if x.shape[0] > 4:", hata_ozeti(e, 4))

    class Veri(torch.nn.Module):
        def forward(self, x):
            return x.sin() if x.sum() > 0 else x.cos()

    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            torch.export.export(Veri(), (torch.randn(3),))
    except Exception as e:
        print("veri koşulu if x.sum() > 0:", hata_ozeti(e, 1)[:160])

    sonuc_yaz(cekirdek_dugum=cekirdek, atan_dugum=sum(c.values()), ay_dugum=sum(c2.values()), ay_op=len(c2))


# =============================================================== ayrisma
def asama_ayrisma():
    print("=== Core ATen ayrışması: tek operatörlü modüller ===")
    x = torch.randn(1, 4, 3, 3)

    def liste(mod, ad):
        ep = torch.export.export(mod, (x,)).run_decompositions()
        ops = [str(n.target).replace("aten.", "").replace(".default", "").replace(".Tensor", "").replace(".Scalar", "")
               for n in ep.graph.nodes if n.op == "call_function"]
        print(f"  {ad:14s}: {' -> '.join(ops)}")

    liste(torch.nn.Hardswish(), "Hardswish")
    liste(torch.nn.Hardsigmoid(), "Hardsigmoid")
    bn = torch.nn.BatchNorm2d(4).eval()
    liste(bn, "BatchNorm2d")
    print("=== MobileNetV3-small: eğitim IR'sindeki bütün operatörler ===")
    m = model()
    c = op_say(torch.export.export(m, (girdi(1),)))
    for k, v in c.most_common():
        print(f"  {v:4d}  {k}")
    h, hs = c["aten.hardswish_.default"], c["aten.hardsigmoid.default"]
    print(f"  elle: add = 3'ün eklenmesi: hardswish {h} + hardsigmoid {hs} + artık toplama {c['aten.add_.Tensor']} = {h + hs + c['aten.add_.Tensor']}")
    print(f"  elle: mul = hardswish {h} + SE ölçekleme {c['aten.mul.Tensor']} = {h + c['aten.mul.Tensor']}; div = hardswish {h} + hardsigmoid {hs} = {h + hs}")


# =============================================================== aoti
def asama_aoti():
    from torch.export import Dim
    vc_ortami()
    print("=== AOTInductor: .pt2 paketi (CPU) ===")
    m = model()
    ep = torch.export.export(m, (girdi(2),), dynamic_shapes=({0: Dim("batch", min=1, max=BMAX)},))
    t = time.perf_counter()
    yol = torch._inductor.aoti_compile_and_package(ep, package_path=str(PT2))
    sure = time.perf_counter() - t
    print(f"derleme süresi {sure:.1f} s; paket {PT2.name}: {mb(PT2):.2f} MiB")
    import zipfile
    with zipfile.ZipFile(PT2) as z:
        adlar = [i.filename for i in z.infolist()]
        boyut = {i.filename: i.file_size for i in z.infolist()}
    print(f"paket içi dosya sayısı {len(adlar)}; uzantılar:", dict(Counter(Path(a).suffix for a in adlar)))
    for a in adlar:
        if a.endswith((".pyd", ".dll", ".so", ".cpp", ".json")) and boyut[a] > 20000:
            print(f"  {a}  {boyut[a] / 2**20:.2f} MiB")
    torch.save(girdi(8, 7), GIRDI)
    torch.save({b: m(girdi(b, 7)) for b in (1, 8, 33, 65)}, REF)
    sonuc_yaz(aoti_sure=sure, pt2_mib=mb(PT2))
    print("--- ayrı süreç ---")
    r = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__)), "--asama", "aoti_yukle"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("\n".join(l for l in r.stdout.splitlines()))
    if r.returncode:
        print("HATA:", r.stderr[-800:])
    # aynı süreçte eager ve ExportedProgram taban çizgileri
    torch.set_num_threads(4)
    xb = girdi(1, 9)
    with torch.inference_mode():
        e50, e95 = olc(lambda: m(xb))
        ex = ep.module()
        x50, x95 = olc(lambda: ex(xb))
    print(f"eager (4 iş parçacığı) batch=1: p50 {e50:.2f} ms, p95 {e95:.2f} ms")
    print(f"ExportedProgram.module() batch=1: p50 {x50:.2f} ms, p95 {x95:.2f} ms")
    sonuc_yaz(eager_p50=e50, eager_p95=e95, ep_p50=x50, ep_p95=x95)


def asama_aoti_yukle():
    t = time.perf_counter()
    pkg = torch._inductor.aoti_load_package(str(PT2))
    yuk = time.perf_counter() - t
    print(f"yükleme {yuk * 1e3:.0f} ms; 'torchvision' içe aktarıldı mı: {'torchvision' in sys.modules}")
    ref = torch.load(REF)
    for b in (1, 8, 33):
        y = pkg(girdi(b, 7))
        d = float((y - ref[b]).abs().max())
        print(f"  batch={b:2d}: çıktı {tuple(y.shape)}  maks fark (eager'a göre) {d:.3e}  SQNR {sqnr(ref[b], y):.1f} dB")
    try:
        y = pkg(girdi(65, 7))
        print(f"  batch=65 (Dim üst sınırı 64'ün üstü): HATA YOK; çıktı {tuple(y.shape)}; maks fark {float((y - ref[65]).abs().max()):.3e}")
    except Exception as e:
        print("  batch=65:", hata_ozeti(e, 1)[:150])
    torch.set_num_threads(4)
    xb = girdi(1, 9)
    p50, p95 = olc(lambda: pkg(xb))
    print(f"AOTI paketi (4 iş parçacığı) batch=1: p50 {p50:.2f} ms, p95 {p95:.2f} ms")
    sonuc_yaz(aoti_yukle_ms=yuk * 1e3, aoti_p50=p50, aoti_p95=p95)
    sys.stdout.flush()
    os._exit(0)   # Windows'ta .pyd paketinin kapanış temizliği bu sürümde segfault veriyor (bkz. ders: Hatalar)


# =============================================================== executorch
def pte_olc(yol, x, ref, ad):
    from executorch.runtime import Runtime
    prog = Runtime.get().load_program(str(yol))
    yontem = prog.load_method("forward")
    y = yontem.execute([x])[0]
    fark = float((y - ref).abs().max())
    p50, p95 = olc(lambda: yontem.execute([x]))
    print(f"  {ad}: boyut {os.path.getsize(yol)} B ({mb(yol):.2f} MiB); maks fark {fark:.3e}; SQNR {sqnr(ref, y):.1f} dB; gecikme p50 {p50:.2f} ms, p95 {p95:.2f} ms")
    return dict(bayt=os.path.getsize(yol), fark=fark, sqnr=sqnr(ref, y), p50=p50, p95=p95)


def asama_executorch():
    import executorch
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge, to_edge_transform_and_lower
    print(f"executorch {executorch.__version__ if hasattr(executorch, '__version__') else '1.6.0 (pip)'}")
    m = model()
    x = girdi(1, 9)
    with torch.inference_mode():
        ref = m(x)
    ep = torch.export.export(m, (x,))

    print("=== a) temsilcisiz: to_edge -> to_executorch (taşınabilir çekirdekler) ===")
    t = time.perf_counter()
    edge = to_edge(ep)
    c = op_say(edge.exported_program())
    print(f"  Edge dilinde {sum(c.values())} düğüm, {len(c)} ayrı operatör; ilk 5:")
    for k, v in c.most_common(5):
        print(f"    {v:4d}  {k}")
    et = edge.to_executorch()
    PTE_PORT.write_bytes(et.buffer)
    print(f"  dönüştürme {time.perf_counter() - t:.1f} s")
    r_port = pte_olc(PTE_PORT, x, ref, "taşınabilir .pte")

    print("\n=== b) XNNPACK temsilcisi: to_edge_transform_and_lower ===")
    t = time.perf_counter()
    edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    c = op_say(edge.exported_program())
    print(f"  bölümlemeden sonra graf: {sum(c.values())} düğüm; temsilci çağrısı: {c.get('executorch_call_delegate', 0)}; kalan:")
    for k, v in c.most_common(5):
        print(f"    {v:4d}  {k}")
    et = edge.to_executorch()
    PTE_XNN.write_bytes(et.buffer)
    print(f"  dönüştürme {time.perf_counter() - t:.1f} s")
    print("  program yöntemleri:", [met for met in et.exported_program().graph_signature.user_inputs][:1], "-> forward")
    r_xnn = pte_olc(PTE_XNN, x, ref, "XNNPACK .pte")

    print("\n=== c) torch kıyas: aynı girdide eager (4 iş parçacığı) ===")
    torch.set_num_threads(4)
    with torch.inference_mode():
        e50, e95 = olc(lambda: m(x))
    print(f"  eager: p50 {e50:.2f} ms, p95 {e95:.2f} ms")
    sonuc_yaz(port=r_port, xnn=r_xnn, eager2_p50=e50, eager2_p95=e95)


# =============================================================== pt2e
def asama_pt2e():
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer, get_symmetric_quantization_config
    from executorch.exir import to_edge_transform_and_lower
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    m = model()
    x = girdi(1, 9)
    with torch.inference_mode():
        ref = m(x)
    print("=== PT2E: export -> prepare -> kalibrasyon -> convert -> lower ===")
    # PT2E, eğitim IR'sinden çıkarılan modülde çalışır
    gm = torch.export.export(m, (girdi(1),)).module()
    q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    t = time.perf_counter()
    p = prepare_pt2e(gm, q)
    n_g = sum(1 for n in p.graph.nodes if n.op == "call_module" and "activation_post_process" in str(n.target))
    print(f"  prepare_pt2e: {n_g} gözlemci (activation_post_process)")
    with torch.inference_mode():
        for i in range(32):          # kalibrasyon: rastgele girdi (gerçek veri yok; bkz. dersin uyarısı)
            p(girdi(1, 100 + i))
    qm = convert_pt2e(p)
    print(f"  kalibrasyon+convert {time.perf_counter() - t:.1f} s")
    ops = Counter(str(n.target) for n in qm.graph.nodes if n.op == "call_function")
    qd = {k: v for k, v in ops.items() if "quantize_per" in k or "dequantize_per" in k}
    print("  nicemleme düğümleri:", dict(sorted(qd.items())))
    with torch.inference_mode():
        yq = qm(x)
    print(f"  FP32'ye göre (nicemlenmiş graf, ExecuTorch öncesi): SQNR {sqnr(ref, yq):.1f} dB; en büyük sınıf aynı mı: {int(ref.argmax()) == int(yq.argmax())}")
    ep = torch.export.export(qm, (x,))
    edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    c = op_say(edge.exported_program())
    print(f"  temsilci çağrısı: {c.get('executorch_call_delegate', 0)}; temsilci dışı kalan düğüm: {sum(c.values()) - c.get('executorch_call_delegate', 0)}")
    PTE_INT8.write_bytes(edge.to_executorch().buffer)
    r = pte_olc(PTE_INT8, x, ref, "INT8 .pte")
    # birkaç girdide en büyük sınıf uyumu (rastgele ağırlık: doğruluk değil, sadakat)
    from executorch.runtime import Runtime
    yont = Runtime.get().load_program(str(PTE_INT8)).load_method("forward")
    yont32 = Runtime.get().load_program(str(PTE_XNN)).load_method("forward")
    uyum, sq = 0, []
    N = 50
    with torch.inference_mode():
        for i in range(N):
            xi = girdi(1, 500 + i)
            a, b = yont32.execute([xi])[0], yont.execute([xi])[0]
            uyum += int(a.argmax() == b.argmax())
            sq.append(sqnr(a, b))
    print(f"  {N} yeni girdide FP32-XNNPACK ile INT8-XNNPACK en büyük sınıf uyumu: {uyum}/{N}; SQNR ortalama {statistics.mean(sq):.1f} dB (en küçük {min(sq):.1f})")
    sonuc_yaz(int8=r, uyum=uyum, uyum_n=N, int8_sq_ort=statistics.mean(sq))


# =============================================================== sekil
def asama_sekil():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = sonuc_oku()
    ad = ["eager\n(PyTorch)", "ExportedProgram\n.module()", "AOTI .pt2\n(CPU)", "ExecuTorch\ntaşınabilir", "ExecuTorch\nXNNPACK FP32", "ExecuTorch\nXNNPACK INT8"]
    p50 = [d["eager_p50"], d["ep_p50"], d["aoti_p50"], d["port"]["p50"], d["xnn"]["p50"], d["int8"]["p50"]]
    p95 = [d["eager_p95"], d["ep_p95"], d["aoti_p95"], d["port"]["p95"], d["xnn"]["p95"], d["int8"]["p95"]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    renk = ["#8a8f98", "#8a8f98", "#2b6cb0", "#c05621", "#2f855a", "#276749"]
    ax[0].bar(ad, p50, color=renk)
    ax[0].errorbar(range(len(ad)), p50, yerr=[[0] * len(ad), [b - a for a, b in zip(p50, p95)]], fmt="none", ecolor="k", capsize=3)
    ax[0].set_ylabel("gecikme (ms), batch 1: p50, çubuk = p95\n(ET = ExecuTorch)")
    ax[0].tick_params(axis="x", labelsize=7)
    boy = [d["pt2_mib"], d["port"]["bayt"] / 2**20, d["xnn"]["bayt"] / 2**20, d["int8"]["bayt"] / 2**20]
    ax[1].bar(["AOTI .pt2", ".pte\ntaşınabilir", ".pte\nXNNPACK FP32", ".pte\nXNNPACK INT8"], boy, color=["#2b6cb0", "#c05621", "#2f855a", "#276749"])
    for i, v in enumerate(boy):
        ax[1].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax[1].set_ylabel("dosya boyutu (MiB)")
    fig.suptitle("MobileNetV3-small (rastgele ağırlık), CPU, batch 1")
    fig.tight_layout()
    fig.savefig(CIKTI / "0018_gecikme_boyut.png", dpi=130)
    print("kaydedildi:", CIKTI / "0018_gecikme_boyut.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", required=True)
    a = ap.parse_args()
    {"elle": asama_elle, "yakala": asama_yakala, "ayrisma": asama_ayrisma, "aoti": asama_aoti, "aoti_yukle": asama_aoti_yukle,
     "executorch": asama_executorch, "pt2e": asama_pt2e, "sekil": asama_sekil}[a.asama]()


if __name__ == "__main__":
    main()
