def maske_iou(d, g, kal):
    cik = np.zeros((len(d), len(g)))
    di = d[:, 0].astype(int)
    gi = g[:, 0].astype(int)
    for p, a in enumerate(di):
        for q, b in enumerate(gi):
            k = kesisim_rle(DT_RLE[a], GT_RLE[b])
            u = DT_ALAN[a] if kal[q] else DT_ALAN[a] + GT_ALAN[b] - k
            cik[p, q] = k / u if u > 0 else 0.0
    return cik

orijinal = M14.coco_bbox_iou
t0 = time.time()
M14.coco_bbox_iou = maske_iou
try:
    ap_m = M14.coco_degerlendir(gt_m, dets_m, img_ids=IMG)["stats"]
finally:
    M14.coco_bbox_iou = orijinal
