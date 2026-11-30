# Aşama 9 — ortak kaynaklar ve kurallar

Araştırma: 2026-12-01. Metinler `asama-9/kaynaklar/metin/` altında (git'e girmez).

| Ders | Kaynak | Metin / adres |
|---|---|---|
| 0001, 0004 | Keshav. How to Read a Paper. ACM SIGCOMM CCR 37(3), 2007 | keshav2007.txt |
| 0002 | arXiv API kullanım kılavuzu (sorgu sözdizimi, Atom çıktısı, istek sıklığı sınırı: 3 saniyede bir) | https://info.arxiv.org/help/api/user-manual.html |
| 0002 | Papers with Code'un kapanması (2025) ve yerine Hugging Face Papers; OpenReview | https://huggingface.co/papers, https://openreview.net |
| 0003 | Konferans tarihleri ve hakem süreçleri: CVPR/ICCV/ECCV, NeurIPS, ICLR, ICML resmî siteleri; ICLR ve NeurIPS'in OpenReview kullanımı | resmî siteler |
| 0005 | Hamming. You and Your Research (1986 konuşması); Schulman. An Opinionated Guide to ML Research (2020); Karpathy. A Survival Guide to a PhD (2016) | https://www.cs.virginia.edu/~robins/YouAndYourResearch.html , http://joschu.net/blog/opinionated-guide-ml-research.html , https://karpathy.github.io/2016/09/07/phd/ |
| 0006, 0009 | Pineau ve ark. Improving Reproducibility in ML Research (NeurIPS 2019 yeniden üretilebilirlik programı ve kontrol listesi) | 2003.12206.txt |
| 0007-0008 | Henderson ve ark. Deep RL that Matters (tohum varyansı); Bouthillier ve ark. Accounting for Variance in ML Benchmarks; Dodge ve ark. Show Your Work (beklenen doğrulama başarımı); Demšar. Statistical Comparisons of Classifiers over Multiple Data Sets (JMLR 2006) | 1709.06560, 2103.03098, 1909.03004, demsar2006 |
| 0010 | GitHub "Contributing" rehberleri; pre-commit belgesi | https://pre-commit.com |
| 0011 | Kaggle belgeleri (yarışma kuralları, çözüm yazıları) | https://www.kaggle.com/docs |
| 0012 | Distill: Olah, Carter. Research Debt (2017); Distill yazım ilkeleri | https://distill.pub/2017/research-debt/ |
| 0013 | Matplotlib belgesi (rcParams, savefig); Excalidraw | https://matplotlib.org |
| 0014 | Manim Community belgesi | https://docs.manim.community |
| 0015-0016 | Medium yardım merkezi (dağıtım, istatistikler) | https://help.medium.com |

## Kurallar
- Ortam: `C:/iyex/githup/ml-yol-haritasi/asama-2/.venv/Scripts/python.exe` (NumPy, SciPy, Matplotlib, pandas). Manim kurulu değil: Ders 0014'te `pip install manim` aynı ortama denenir; kurulamazsa (LaTeX/FFmpeg eksik) sahne kodu verilir, "bu makinede çalıştırılmadı" diye işaretlenir.
- arXiv API çağrısı gerçek ağ isteğidir: en çok 1 istek, 3 saniye bekleme kuralına uy; çıktı derse konur.
- Kişisel veri yazılmaz. Medium istatistikleri için örnek CSV kodla üretilir (gerçek değer değil), derste "örnek veri" diye belirtilir.
- Aşama 3, Ders 0030'daki `tohum_sabitle` fonksiyonu ve Aşama 3 YAZI-PLANI.md'deki Medium kuralları (asama-3/YAZI-PLANI.md) kaynak olarak okunur.
- Yeni konferans tarihleri ya da 2025-2026 bilgisi doğrulanamıyorsa yazılmaz; "resmî siteden bakılır" denir.
