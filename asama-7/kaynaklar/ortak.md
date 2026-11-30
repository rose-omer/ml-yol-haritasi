# Aşama 7 — ortak kaynaklar, kurallar ve modül notları

Araştırma: 2026-12-01. Metinler `asama-7/kaynaklar/metin/` altında (git'e girmez; dosya adı arXiv numarasıdır; `gpt2.txt` GPT-2 raporu, `slp3.txt` Jurafsky-Martin kitabı). Bölüm ve denklem numaralarını metinden doğrula.

## Kaynaklar
| Ders | Kaynak | Metin |
|---|---|---|
| 0001 | Jurafsky, Martin. Speech and Language Processing, 3. baskı taslağı: Böl. 3 n-gram dil modelleri (yumuşatma, perplexity) | slp3.txt |
| 0002 | Sennrich ve ark. BPE (1508.07909 §3.2, Algoritma 1); GPT-2 bayt düzeyi BPE (gpt2 §2.2) | 1508.07909, gpt2 |
| 0003-0004 | Attention Is All You Need (§3.2) | 1706.03762 |
| 0005-0006 | RoFormer (RoPE, §3.4); Position Interpolation; YaRN (NTK-aware, NTK-by-parts, sıcaklık) | 2104.09864; 2306.15595; 2309.00071 |
| 0007 | RMSNorm; GLU Variants (SwiGLU) | 1910.07467; 2002.05202 |
| 0008 | GPT-2; GPT-3 | gpt2; 2005.14165 |
| 0009 | FineWeb | 2406.17557 |
| 0010 | Kaplan scaling laws; Chinchilla | 2001.08361; 2203.15556 |
| 0011 | QK-norm (ViT-22B); Small-scale proxies (z-kaybı, logit büyümesi); μP | 2302.05442; 2309.14322; 2203.03466 |
| 0012 | Nucleus sampling; Speculative decoding | 1904.09751; 2211.17192 |
| 0013 | MQA; GQA | 1911.02150; 2305.13245 |
| 0014 | Online softmax; FlashAttention; FlashAttention-2 | 1805.02867; 2205.14135; 2307.08691 |
| 0015 | GPTQ; AWQ; LLM.int8() | 2210.17323; 2306.00978; 2208.07339 |
| 0016 | vLLM / PagedAttention | 2309.06180 |
| 0018 | InstructGPT | 2203.02155 |
| 0019 | LoRA | 2106.09685 |
| 0020 | QLoRA (NF4, çift nicemleme) | 2305.14314 |
| 0021 | PPO; DeepSeekMath (GRPO); DeepSeek-R1 | 1707.06347; 2402.03300; 2501.12948 |
| 0022 | DPO | 2305.18290 |
| 0023 | Adding Error Bars to Evals | 2411.00640 |
| 0025 | RAG; DPR | 2005.11401; 2004.04906 |
| 0026 | ReAct; Toolformer | 2210.03629; 2302.04761 |
| 0028 | CLIP; SigLIP | 2103.00020; 2303.15343 |
| 0029 | BLIP-2 | 2301.12597 |
| 0030 | LLaVA; LLaVA-1.5 | 2304.08485; 2310.03744 |
| 0031-0032 | Qwen2-VL (M-RoPE, dinamik çözünürlük); Qwen2.5-VL | 2409.12191; 2502.13923 |
| 0033 | In-context Learning and Induction Heads; Sparse Autoencoders Find Highly Interpretable Features | 2209.11895; 2309.08600 |

İndirilmeyenler (adla anılır, numara verilmez): Pass@k tahmincisi (Chen ve ark. 2021, Codex) — formül derste türetilir; BM25 (Robertson); RRF (Cormack 2009); MinHash (Broder 1997); TinyStories (Eldan, Li 2023); Bradley-Terry.

## Ortam
- `C:/iyex/githup/ml-yol-haritasi/asama-7/.venv-gpu/Scripts/python.exe`: torch cu132, transformers, trl, peft, bitsandbytes, tiktoken, datasets, faiss-cpu, sentence-transformers, transformer_lens, einops. Kurulu sürümler (2026-12-01): torch 2.15.0+cu132 (CUDA açık), transformers 5.23.0, trl 1.19.0, peft 0.22.0, bitsandbytes 0.50.2, tiktoken 0.14.0, faiss 1.16.0, sentence-transformers 6.3.0, datasets 5.2.0. Derste kurulu paketten okunan sürüm yazılır.
- GPU kuralı: her GPU betiği `C:/iyex/githup/ml-yol-haritasi/araclar/gpu_calistir.py` ile (tek GPU süreci + bellek kapısı). GPU'nun ~7 GB'ı canlı uygulamada; tepe bellek 6 GB altında. Tek çalıştırma ≤ 15 dakika: model boyutları ve token bütçesi buna göre küçültülür (müfredattaki "birkaç saat" yerine), derste yazılır.
- Veri `asama-7/veri/` (git dışı). TinyShakespeare (karpathy/char-rnn ham dosyası) ya da HF `roneneldan/TinyStories` alt kümesi; Türkçe metin için HF `wikimedia/wikipedia` "20231101.tr" küçük alt kümesi ya da kodda üretilen metin.
- Açık modeller (yalnız resmî HF depoları): `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2-VL-2B-Instruct` ya da `Qwen/Qwen2.5-VL-3B-Instruct` (bellek yetmezse 2B, derste yazılır), `Salesforce/blip2-opt-2.7b` (8-bit/4-bit), `google/siglip-base-patch16-224`, `sentence-transformers/all-MiniLM-L6-v2`, `gpt2` (TransformerLens).
- **vLLM Windows'ta resmî olarak desteklenmez:** Ders 0016'da blok ayırıcı simülasyonu çalıştırılır; vLLM ölçümü "bu makinede çalıştırılmadı" diye işaretlenir, karşılaştırma HF `generate` ile eşzamanlı batch ölçümüyle yapılır.
- Ders bağımlılıkları: 0008 GPT'si 0010-0015'te, 0017 GPT'si 0018-0021 ve 0033'te kullanılır; dosyalar `asama-7/kod/` altında. Paralel yazımda dosya yoksa kendi dosyanda aynı arayüzü kur, "Ders 00NN'deki modelin aynısı" de; başka dersin dosyasını değiştirme.

## Dikkat (formüller)
- Perplexity \(= \exp(-\frac1N\sum\ln p)\); taban kuralı Aşama 1, Ders 0006 ile aynı.
- RoPE: \(\theta_i = b^{-2i/d}\), \(b = 10000\). PI: konum \(m \to m/s\). NTK-aware: \(b' = b\,s^{d/(d-2)}\). YaRN ayrıntıları 2309.00071'den.
- SwiGLU gizli boyutu \(\frac{2}{3}\cdot 4d\) (2002.05202 ve LLaMA geleneği; kaynakta bul).
- Chinchilla: \(C \approx 6ND\); en iyi \(D/N \approx 20\) (2203.15556; tablo değerini metinden al).
- GQA: \(H_{kv}\) grup; KV önbellek belleği \(2 \cdot L \cdot H_{kv} \cdot d_h \cdot T \cdot\) bayt.
- DPO kaybı (2305.18290 (7)); örtük ödül \(\beta\ln\frac{\pi_\theta}{\pi_{ref}}\).
- GRPO avantajı grup içi standartlaştırma (2402.03300 §4.1).
- NF4 kod tablosu (2305.14314 §3, (4)); bitsandbytes tablosuyla karşılaştırma.
- pass@k yansız tahmincisi \(1 - \binom{n-c}{k}/\binom{n}{k}\).
