"""GPU kullanan betiği tek seferde bir süreç olacak biçimde çalıştırır.

Kullanım:
    python araclar/gpu_calistir.py <python.exe> <betik.py> [argümanlar...]

- Kilit: araclar/.gpu.kilit dosyasında özel kilit; başka süreç GPU'dayken bekler.
- Bellek kapısı: boş commit 8 GB altındaysa başlamaz, bekler (en çok 30 dk).
- Betiğin çıkış kodunu döndürür.
"""
import msvcrt
import os
import subprocess
import sys
import time

KOK = os.path.dirname(os.path.abspath(__file__))
KILIT = os.path.join(KOK, ".gpu.kilit")


def bos_commit_gb():
    cikti = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB"],
        capture_output=True, text=True).stdout.strip().replace(",", ".")
    try:
        return float(cikti)
    except ValueError:
        return 99.0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    with open(KILIT, "a+") as f:
        bekleme = time.time()
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.time() - bekleme > 7200:
                    print("GPU kilidi 120 dakikada alınamadı.", file=sys.stderr)
                    return 3
                time.sleep(5)
        try:
            bas = time.time()
            while bos_commit_gb() < 8.0:
                if time.time() - bas > 1800:
                    print("Bellek kapısı: boş commit 8 GB altında, iş başlamadı.", file=sys.stderr)
                    return 4
                time.sleep(15)
            komut = [os.path.abspath(sys.argv[1])] + sys.argv[2:]
            return subprocess.call(komut)
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    sys.exit(main())
