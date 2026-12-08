def sam2_izle(m2, p2, fr, noktalar):
    """0. kareye ön plan noktaları ver, bütün videoya yay. Dönen: maskeler {t: (H,W) bool}, nesne-var logiti {t}, kare başına ms listesi."""
    H, W = fr[0].shape[:2]
    s = p2.init_video_session(video=fr, inference_device=CIHAZ, dtype=torch.float32)
    p2.add_inputs_to_inference_session(inference_session=s, frame_idx=0, obj_ids=1, input_points=[[list(map(list, noktalar))]],
                                       input_labels=[[[1] * len(noktalar)]])
    m2(inference_session=s, frame_idx=0)
    maske, skor, sure = {}, {}, []
    it = m2.propagate_in_video_iterator(s)
    while True:
        sync(); t = time.perf_counter()
        try:
            oo = next(it)
        except StopIteration:
            break
        sync(); sure.append((time.perf_counter() - t) * 1000)
        mk = F.interpolate(oo.pred_masks[:, :1].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0
        maske[oo.frame_idx] = mk.cpu().numpy()
        skor[oo.frame_idx] = float(oo.object_score_logits.flatten()[0])
    return maske, skor, sure
