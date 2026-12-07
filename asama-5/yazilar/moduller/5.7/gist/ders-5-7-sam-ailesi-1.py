def sam1_calistir(proc, m, im, noktalar, etiket=None, coklu=True, emb=None):
    """im PIL; noktalar [(x, y), ...] orijinal piksel. Dönen: (maskeler (3|1, H, W) bool, iou_tahmin (3|1,), emb)."""
    inp = proc(im, input_points=[[list(map(list, noktalar))]], input_labels=[[etiket or [1] * len(noktalar)]], return_tensors="pt").to(CIHAZ)
    if emb is None:
        emb = m.get_image_embeddings(inp["pixel_values"])
    o = m(image_embeddings=emb, input_points=inp["input_points"], input_labels=inp["input_labels"], multimask_output=coklu)
    mk = proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
    return mk.numpy().astype(bool), o.iou_scores[0, 0].cpu().numpy(), emb
