def profilden_atama(yol, saglayici, feeds, secenek=None):
    """Profil günlüğünden her düğümün hangi sağlayıcıda koştuğunu oku: {sağlayıcı: sayı}, {(op, sağlayıcı): sayı}."""
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = g("profil")
    s = ort.InferenceSession(str(yol), so, providers=saglayici, provider_options=secenek)
    s.run(None, feeds)
    s.run(None, feeds)
    f = s.end_profiling()
    olay = json.load(open(f))
    os.remove(f)
    dugum = [e for e in olay if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    # iki koşu: ikinci koşu = son yarı
    dugum = dugum[len(dugum) // 2:]
    sag = collections.Counter(e["args"].get("provider") for e in dugum)
    opsag = collections.Counter((e["args"].get("op_name"), e["args"].get("provider")) for e in dugum)
    return s, sag, opsag
