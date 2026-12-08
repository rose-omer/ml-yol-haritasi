        cek = rng.choice(klipler, len(klipler), replace=True)
        yeni, eski = [], {}
        for r, c in enumerate(cek):
            for i in kare_klip[c]:
                nid = r * 100000 + i; yeni.append(nid); eski.setdefault(i, []).append(nid)
        g = {"images": [dict(gt_im[i], id=n) for i in eski for n in eski[i]], "categories": gt_val["categories"],
             "annotations": [dict(a, image_id=n, id=len(gt_val["annotations"]) + n * 10 + k) for i in eski for n in eski[i] for k, a in enumerate(gt_an.get(i, []))]}
        for ad in ADS:
            d = [dict(x, image_id=n) for x in dets[ad] if x["image_id"] in eski for n in eski[x["image_id"]]]
            bs_ap[ad].append(d14.pycoco(g, d).stats[0] * 100)
