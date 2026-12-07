# Modül görsellerini (gorsel/*.png) 256 renkli PNG'ye çevirir; fark gözle görülmeyecekse yerinde yazar.
# Neden: GitHub Pages sitesi en çok 1 GB olabilir; metin kartları böyle ~3 kat küçülür.
# Fotoğraflı görsel (piksellerin %0.2'sinden çoğu 12 tondan fazla değişir) olduğu gibi kalır.
# Kullanım: python gorsel_kucult.py <modül klasörü> [<modül klasörü> ...]
import io, sys
from pathlib import Path
from PIL import Image, ImageChops

ESIK_TON, ESIK_ORAN = 12, 0.002

for d in sys.argv[1:]:
    once = sonra = atla = 0
    for f in sorted((Path(d) / "gorsel").glob("*.png")):
        im = Image.open(f)
        boyut = f.stat().st_size
        once += boyut
        if im.mode == "P":                        # daha önce küçültülmüş
            sonra += boyut; continue
        rgb = im.convert("RGB")
        q = rgb.quantize(256, method=Image.Quantize.MEDIANCUT)
        h = ImageChops.difference(rgb, q.convert("RGB")).convert("L").histogram()
        o = io.BytesIO(); q.save(o, "PNG", optimize=True)
        if sum(h[ESIK_TON:]) / sum(h) < ESIK_ORAN and o.tell() < boyut:
            f.write_bytes(o.getvalue()); sonra += o.tell()
        else:
            sonra += boyut; atla += 1
    print(f"{d}: {once / 1e6:.0f} MB -> {sonra / 1e6:.0f} MB, {atla} görsel olduğu gibi", flush=True)
