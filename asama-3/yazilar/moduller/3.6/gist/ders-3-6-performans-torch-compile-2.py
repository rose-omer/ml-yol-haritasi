# Ders 28 (PyTorch): zaman ölçümü, bellek ölçümü, channels_last, cudnn.benchmark, torch.compile
import statistics
import time
import torch
from torch import nn

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
cuda_var = cihaz == "cuda"


def zaman_olc(fn, isinma=3, tekrar=10):
    """fn()'in süresini ms olarak ölç; (ortalama, sapma, medyan) döndür. GPU'da CUDA olayları kullanılır."""
    for _ in range(isinma):                              # ısınma: derleme, cudnn seçimi, bellek ayırma burada biter
        fn()
    if cuda_var:
        torch.cuda.synchronize()                         # ısınma işleri bitsin
    sureler = []
    for _ in range(tekrar):
        if cuda_var:
            basla = torch.cuda.Event(enable_timing=True)   # GPU zaman damgası
            bitir = torch.cuda.Event(enable_timing=True)
            basla.record()                               # GPU kuyruğuna "başla" işareti koy
            fn()
            bitir.record()                               # GPU kuyruğuna "bitir" işareti koy
            torch.cuda.synchronize()                     # bitene kadar bekle; yoksa elapsed_time hata verir
            sureler.append(basla.elapsed_time(bitir))    # milisaniye
        else:
            t0 = time.perf_counter()
            fn()
            sureler.append((time.perf_counter() - t0) * 1000.0)
    return statistics.mean(sureler), statistics.stdev(sureler), statistics.median(sureler)


def bellek_olc(fn):
    """fn()'in GPU tepe belleğini MiB olarak döndür (CPU'da None)."""
    if not cuda_var:
        return None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()                 # tepe sayacını sıfırla
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20   # tensörlerin tuttuğu en çok bellek (bayt -> MiB)


# Küçük evrişimli model: ölçüm hafif kalsın
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
    nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10),
).to(cihaz)
x = torch.randn(8, 3, 32, 32, device=cihaz)

if cuda_var:
    torch.backends.cudnn.benchmark = True                # girdi şekli sabitse en hızlı evrişim algoritmasını seç

def ileri():
    with torch.no_grad():
        model(x)

print("eager      :", zaman_olc(ileri))

# --- channels_last: model ve girdi aynı bellek biçiminde olmalı ---
model_cl = model.to(memory_format=torch.channels_last)   # Module.to yerinde çalışır: model de değişir
x_cl = x.to(memory_format=torch.channels_last)
print("adımlar NCHW:", x.stride(), "| channels_last:", x_cl.stride())
print("channels_last mi:", x_cl.is_contiguous(memory_format=torch.channels_last))

def ileri_cl():
    with torch.no_grad():
        model_cl(x_cl)

print("channels_last:", zaman_olc(ileri_cl))

# --- torch.compile: ilk çağrı derleme süresini içerir; ısınmadan sonra ölç ---
derli = torch.compile(model_cl)                          # varsayılan: inductor arka ucu, mode=None
def ileri_derli():
    with torch.no_grad():
        derli(x_cl)

t0 = time.perf_counter(); ileri_derli()                  # ilk çağrı: izleme + derleme
if cuda_var: torch.cuda.synchronize()
print("ilk compile çağrısı (ms):", (time.perf_counter() - t0) * 1000.0)
print("compile    :", zaman_olc(ileri_derli))           # ısınmış çağrılar
# mode seçenekleri: "default", "reduce-overhead" (CUDA graph), "max-autotune"
# derli2 = torch.compile(model_cl, mode="max-autotune")   # derleme çok daha uzun sürer

# --- graf kırılmasını görmek için: fullgraph=True ilk kırılmada hata verir ---
# torch._logging.set_logs(graph_breaks=True)             # kırılmaları günlüğe yaz
# torch.compile(model_cl, fullgraph=True)(x_cl)

# --- bellek ---
print("tepe bellek MiB:", bellek_olc(ileri))

# --- veri aktarımı: pin_memory ve non_blocking ---
if cuda_var:
    ana = torch.randn(1024, 1024).pin_memory()           # sabitlenmiş (page-locked) ana bellek
    gpu = ana.to(cihaz, non_blocking=True)               # eşzamansız kopya: CPU beklemeden devam eder
    torch.cuda.synchronize()                             # kopyanın bittiğinden emin ol

# --- profil: hangi işlem zaman yiyor? ---
from torch.profiler import profile, ProfilerActivity
etkinlik = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda_var else [])
with profile(activities=etkinlik, record_shapes=True) as prof:
    ileri()
sirala = "cuda_time_total" if cuda_var else "cpu_time_total"
print(prof.key_averages().table(sort_by=sirala, row_limit=8))
