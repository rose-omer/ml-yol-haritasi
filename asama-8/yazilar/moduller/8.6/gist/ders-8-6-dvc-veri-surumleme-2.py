stages:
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
