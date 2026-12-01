# Aşama 8 — ortak kaynaklar, kurallar ve modül notları

Araştırma: 2026-12-01. Metinler `asama-8/kaynaklar/metin/` altında (git'e girmez; dosya adı arXiv numarasıdır).

## Kaynaklar
| Ders | Kaynak | Metin / adres |
|---|---|---|
| 0001 | Roofline modeli (Williams, Waterman, Patterson, CACM 2009 — PDF erişilemedi, adla); RTX 5070 Ti veri sayfası değerleri NVIDIA resmî ürün sayfasından | https://www.nvidia.com |
| 0002-0004 | CUDA C++ Programming Guide (iş parçacığı hiyerarşisi, bellek hiyerarşisi, akışlar, CUDA Graphs); CUDA C++ Best Practices Guide (birleştirilmiş erişim, paylaşılan bellek bankaları); CuPy belgesi (RawKernel, Stream, Graph) | https://docs.nvidia.com/cuda/ , https://docs.cupy.dev |
| 0005 | Nsight Systems kullanıcı kılavuzu; PyTorch profiler tarifi; NVTX | docs.nvidia.com, docs.pytorch.org |
| 0006-0008 | Jacob ve ark. 2018 (tamsayı aritmetik); Krishnamoorthi 2018 whitepaper; Nagel ve ark. 2021 white paper; Wu ve ark. 2020 (integer quantization, NVIDIA); Hubara ve ark. 2020 (AdaQuant); Bengio ve ark. 2013 (STE) | 1712.05877; 1806.08342; 2106.08295; 2004.09602; 2006.10518; 1308.3432 |
| 0009 | Micikevicius ve ark. FP8 Formats | 2209.05433 |
| 0010 | Han ve ark. 2015 (budama); Deep Compression; Lottery Ticket; 2:4 seyreklik (Mishra ve ark. 2021) | 1506.02626; 1510.00149; 1803.03635; 2104.08378 |
| 0011 | Hinton ve ark. Distilling the Knowledge; DistilBERT | 1503.02531; 1910.01108 |
| 0012-0013 | ONNX belgesi; ONNX Runtime belgesi (yürütme sağlayıcıları, IOBinding, `quantize_static`) | https://onnx.ai , https://onnxruntime.ai/docs |
| 0014-0016 | TensorRT Developer Guide ve Python API; Polygraphy; TensorRT Model Optimizer (ModelOpt) | https://docs.nvidia.com/deeplearning/tensorrt/ |
| 0017 | OpenVINO ve NNCF belgeleri | https://docs.openvino.ai |
| 0018 | `torch.export`, AOTInductor, ExecuTorch belgeleri | https://docs.pytorch.org |
| 0020-0022 | Triton Inference Server belgesi (dinamik batch, model deposu, perf_analyzer) | https://docs.nvidia.com/deeplearning/triton-inference-server/ |
| 0023-0027 | FFmpeg belgesi; GStreamer belgesi; DeepStream SDK belgesi; Jetson Linux / tegrastats belgesi | resmî siteler |
| 0028-0031 | DVC belgesi; MLflow belgesi (model kaydı, takma ad); Sculley ve ark. Hidden Technical Debt (NeurIPS 2015) | techdebt2015.txt, https://dvc.org/doc , https://mlflow.org/docs |

Web belgesinden alınan her iddia için sayfa adresi derste verilir; sürüm numarası kurulu paketten okunur.

## Bu makinede ne var, ne yok (karar)
- Var: RTX 5070 Ti (16 GB; ~7 GB canlı uygulamada), sürücü 621.14, `asama-8/.venv-gpu` (torch cu132, CuPy, ONNX, ONNX Runtime GPU, OpenVINO, NNCF, Ultralytics, MLflow, DVC, PyAV, imageio-ffmpeg; TensorRT pip paketi). Kurulu ve denenmiş sürümler (2026-12-01): torch 2.15.0+cu132, onnx 1.23.2, onnxruntime-gpu 1.32.0 (sağlayıcılar: TensorRT, CUDA, CPU; CUDA ile çalıştırma denendi — `import torch` önce yapılırsa CUDA DLL'leri torch'tan gelir), TensorRT 11.5.0.63 (Python API; `trtexec` ikilisi yok → derste Python API ile eşdeğeri), OpenVINO 2026.5, NNCF 3.4.0, CuPy 14.2.0 (GPU görüyor), Ultralytics 8.4.223, MLflow 3.18.0, DVC 3.67.1, PyAV 19.0.2, imageio-ffmpeg 0.8.2. ModelOpt, Polygraphy, ExecuTorch, LitServe kurulu değil: gerekirse aynı ortama `pip install` denenir; kurulamazsa adım işaretlenir. MLflow içe aktarılırken basılan "agent hint" satırı `MLFLOW_DISABLE_AGENT_HINT=1` ile susturulur.
- Yok: CUDA araç seti (`nvcc`), Nsight Systems/Compute (`nsys`, `ncu`), sistem FFmpeg (imageio-ffmpeg ikilisi kullanılır), GStreamer, DeepStream, Triton (Docker/Linux), Jetson cihazı, mediamtx.
- Kural: çekirdekler CuPy `RawKernel` (NVRTC) ile çalıştırılır; `nvcc` sürümü açıklamalı ek olarak verilir. `nsys`/`ncu`/Triton/DeepStream/GStreamer/Jetson adımları komutlarıyla tam yazılır ve "bu makinede çalıştırılmadı" diye işaretlenir; yerine bu makinede ölçülebilen eşdeğer (PyTorch profiler, CuPy olayları, Python benzetimci, PyAV ile kod çözme, verilen örnek tegrastats günlüğü) çalıştırılır. Uydurma ölçüm yazılmaz.
- GPU kuralı: her GPU betiği `C:/iyex/githup/ml-yol-haritasi/araclar/gpu_calistir.py` ile (tek GPU süreci + bellek kapısı); `torch.profiler` belleği katlar — bellek kapısı ≥ 8 GB boş commit, koşarken 5 GB altına inerse dur. Tek çalıştırma ≤ 15 dakika; tepe GPU belleği 6 GB altında.
- Ağ portları: 8000, 1984, 8554, 8555 yasak. Yerel sunucu (LitServe, MLflow arayüzü, RTSP) gerekiyorsa 8100 ve üstü, açmadan önce boş mu bak; iş bitince kapat.
- Veri ve model: ImageNet yok; doğruluk ölçümü için Imagenette (fast.ai, resmî S3) ya da CIFAR-10 kullanılır, derste yazılır. YOLO: Ultralytics `yolo11n.pt`/kurulu sürümdeki en yeni küçük model; COCO val2017 alt kümesi `asama-5/veri/coco/` (yoksa coco128).

## Dikkat (formüller)
- Afin nicemleme \(q = \mathrm{clip}(\mathrm{round}(x/s) + z, q_{min}, q_{max})\), \(\hat x = s(q - z)\) (1712.05877 (1)); simetrik \(z = 0\).
- SQNR \(= 10\log_{10}(\|x\|^2/\|x - \hat x\|^2)\).
- E4M3: üs yanlılığı 7, en büyük 448; E5M2: yanlılık 15, en büyük 57344 (2209.05433 Tablo 1) — metinden doğrula.
- Damıtma kaybı \(T^2\) çarpanı (1503.02531 §2).
- Roofline: \(P = \min(P_{tepe}, I \cdot B)\), \(I\) = FLOP/bayt.

## Ders 0001'den öğrenilenler
- CuPy NVRTC derlemesi CUDA başlıklarını bulmak için `CUDA_PATH` ister: betiğin başında `os.environ.setdefault("CUDA_PATH", <.venv-gpu>/Lib/site-packages/nvidia/cu13)` (Ders 0001 kodundaki biçim).
- CUDA Programming Guide v13.5 yeni adresi `docs.nvidia.com/cuda/cuda-programming-guide/`; eski `cuda-c-programming-guide` alt sayfaları 404 verir.
- RTX 5070 Ti değerleri: Blackwell whitepaper Tablo 5 (896 GB/s vb.) ve sürücü sorgusu.
