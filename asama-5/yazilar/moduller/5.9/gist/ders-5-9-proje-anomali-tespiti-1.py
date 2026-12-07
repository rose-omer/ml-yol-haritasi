def ders40_yukle():
    izin = {"yerel_ortalama", "yama_ozniteligi", "acgozlu_cekirdek", "kapsama_yaricapi", "en_yakin_komsu",
            "goruntu_skoru", "harita_olustur", "auroc_gpu", "liste", "goruntu_oku", "maske_oku", "kirp", "normalle"}
    ortak = {"ORT", "STD"}
    kaynak = (KOK / "0040_patchcore.py").read_text(encoding="utf-8")
    ns = {"math": math, "torch": torch, "F": F, "np": np, "Image": Image, "ndimage": ndimage, "Path": Path,
          "precision_recall_curve": precision_recall_curve}
    for dugum in ast.parse(kaynak).body:
        ad = dugum.name if isinstance(dugum, ast.FunctionDef) else (
            dugum.targets[0].id if isinstance(dugum, ast.Assign) and isinstance(dugum.targets[0], ast.Name) else None)
        if ad in izin or ad in ortak:
            exec(compile(ast.Module([dugum], []), "0040_patchcore.py", "exec"), ns)
    return ns
