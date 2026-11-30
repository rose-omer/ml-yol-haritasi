# Derin öğrenme çekirdeği — Kaynaklar

Derslerdeki dış bağlantılar yalnız bu listeden seçilir.

## Knowledge

- [Ders: Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) · [Video listesi](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) · [Kod](https://github.com/karpathy/nn-zero-to-hero)
  Ana kaynak. Kullan: otomatik türev, MLP, ilklendirme, BatchNorm, geri yayılımı elle yazma.
- [Repo: micrograd](https://github.com/karpathy/micrograd)
  Skaler otomatik türev motoru. Kullan: Ders 5.
- [Blog: A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/)
  Hata ayıklama sırası. Kullan: Ders 26.
- [Kitap: Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/)
  Başvuru kitabı. Kullan: kayıp, optimizasyon, ilklendirme, düzenlileştirme, genelleme bölümleri.
- [Kitap: Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/)
  Kuramsal temel. Kullan: Bölüm 6 (ileri beslemeli ağlar), 7 (düzenlileştirme), 8 (optimizasyon).
- [Kitap: Dive into Deep Learning](https://d2l.ai/)
  Kodlu anlatım. Kullan: her konunun PyTorch karşılığı.
- [Ders: CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/)
  Otomatik türev ve sistem tarafı. Kullan: Ders 4-6, 24.
- [Ders: MIT 6.7960 Deep Learning](https://deeplearning6-7960.github.io/)
  Teori ve uygulama. Kullan: genelleme, optimizasyon.
- [Repo: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
  Hiperparametre ayarı. Kullan: Ders 13, 26, 30.
- [Blog: PyTorch internals (ezyang)](http://blog.ezyang.com/2019/05/pytorch-internals/)
  Tensör düzeni, dispatch, autograd. Kullan: Ders 24.
- [Doküman: Getting Started with DDP](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)
  Kullan: Ders 29.
- [Doküman: Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
  Kullan: Ders 28.

## Makaleler

- [Batch Normalization (2015)](https://arxiv.org/abs/1502.03167) — Ders 16
- [Layer Normalization (2016)](https://arxiv.org/abs/1607.06450) — Ders 17
- [Root Mean Square Layer Normalization (2019)](https://arxiv.org/abs/1910.07467) — Ders 17
- [Adam (2015)](https://arxiv.org/abs/1412.6980) — Ders 11
- [Decoupled Weight Decay Regularization, AdamW (2019)](https://arxiv.org/abs/1711.05101) — Ders 12
- [Deep Residual Learning, ResNet (2015)](https://arxiv.org/abs/1512.03385) — Ders 18
- [The Lottery Ticket Hypothesis (2019)](https://arxiv.org/abs/1803.03635) — Ders 23
- [Deep Double Descent (2019)](https://arxiv.org/abs/1912.02292) — Ders 20
- [Grokking (2022)](https://arxiv.org/abs/2201.02177) — Ders 23
- [Sharpness-Aware Minimization (2020)](https://arxiv.org/abs/2010.01412) — Ders 23
- [Searching for Activation Functions, Swish/SiLU (2017)](https://arxiv.org/abs/1710.05941) — Ders 2
- [Cyclical Learning Rates for Training Neural Networks (2015)](https://arxiv.org/abs/1506.01186) — Ders 13
- [SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983) — Ders 13
- [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)](https://arxiv.org/abs/1706.02677) — Ders 13, 29
- [Super-Convergence (2017)](https://arxiv.org/abs/1708.07120) — Ders 13
- [On the Variance of the Adaptive Learning Rate and Beyond, RAdam (2019)](https://arxiv.org/abs/1908.03265) — Ders 13
- [Delving Deep into Rectifiers, Kaiming ilklendirmesi (2015)](https://arxiv.org/abs/1502.01852) — Ders 15
- [How Does Batch Normalization Help Optimization? (2018)](https://arxiv.org/abs/1805.11604) — Ders 16
- [Group Normalization (2018)](https://arxiv.org/abs/1803.08494) — Ders 17
- [On Layer Normalization in the Transformer Architecture (2020)](https://arxiv.org/abs/2002.04745) — Ders 17
- [Identity Mappings in Deep Residual Networks (2016)](https://arxiv.org/abs/1603.05027) — Ders 18
- [Deep Networks with Stochastic Depth (2016)](https://arxiv.org/abs/1603.09382) — Ders 18
- [Residual Networks Behave Like Ensembles of Relatively Shallow Networks (2016)](https://arxiv.org/abs/1605.06431) — Ders 18
- [On the difficulty of training Recurrent Neural Networks (2013)](https://arxiv.org/abs/1211.5063) — Ders 19
- [Reconciling modern machine learning practice and the bias-variance trade-off (2019)](https://arxiv.org/abs/1812.11118) — Ders 20
- [Surprises in High-Dimensional Ridgeless Least Squares Interpolation (2019)](https://arxiv.org/abs/1903.08560) — Ders 20
- [Optimal Regularization Can Mitigate Double Descent (2020)](https://arxiv.org/abs/2003.01897) — Ders 20
- [Rethinking the Inception Architecture for Computer Vision, label smoothing (2016)](https://arxiv.org/abs/1512.00567) — Ders 21
- [Understanding the Disharmony between Dropout and Batch Normalization by Variance Shift (2019)](https://arxiv.org/abs/1801.05134) — Ders 21
- [mixup: Beyond Empirical Risk Minimization (2018)](https://arxiv.org/abs/1710.09412) — Ders 22
- [Improved Regularization of Convolutional Neural Networks with Cutout (2017)](https://arxiv.org/abs/1708.04552) — Ders 22
- [Random Erasing Data Augmentation (2020)](https://arxiv.org/abs/1708.04896) — Ders 22
- [On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima (2017)](https://arxiv.org/abs/1609.04836) — Ders 23
- [Sharp Minima Can Generalize For Deep Nets (2017)](https://arxiv.org/abs/1703.04933) — Ders 23
- [Visualizing the Loss Landscape of Neural Nets (2018)](https://arxiv.org/abs/1712.09913) — Ders 23

Derslerde anılan ama arXiv'de bulunmayan kaynaklar: Glorot ve Bengio 2010 (Ders 15), Duchi ve ark. 2011 (Ders 11), Sutskever ve ark. 2013 (Ders 10), Srivastava ve ark. 2014 (Ders 21), Cybenko 1989 ve Hornik ve ark. 1989 (Ders 2).

## Wisdom (Communities)

- Henüz seçilmedi. Öğrenciye sorulacak: PyTorch Forums, r/MachineLearning ya da Türkçe bir topluluk.

## Gaps

- Türkçe, ileri düzey ve güvenilir kaynak yok; dersler bu boşluğu kapatır.
- GPU testleri yapıldı (RTX 5070 Ti, PyTorch 2.15 + CUDA 13.2, Windows 11): AMP, tohum ve deterministik mod, `pin_memory`, torchvision dönüşümleri GPU'da çalıştı. DDP iki süreçle CPU'da (gloo) çalıştı.
- Denenemedi: Windows'ta GPU `torch.compile` (Triton yok; `TritonMissing`) ve çok GPU'lu DDP (NCCL Windows'ta yok; gloo ile CUDA tensörü süreci çökertti). Linux ya da WSL2 gerekir.
- Kitap atıfları doğrulandı: Goodfellow ve Prince bölüm numaraları doğru; d2l.ai bölüm adları güncel sürüme göre düzeltildi. Makalelerin kendi bölüm ve denklem numaraları (Adam, AdamW, SGDR, Glorot, He, BatchNorm, ResNet) kitap denetiminin dışında kaldı.
