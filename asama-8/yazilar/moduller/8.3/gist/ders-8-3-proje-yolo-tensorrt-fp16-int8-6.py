def sonlandir(cikti, esik=0.001, iou=0.7, maks=300, ham=30000):
    """Tek görüntü, (84, 8400): çok etiketli NMS (her (kutu, sınıf) çifti aday), torchvision batched_nms."""
    import torch
    import torchvision
    kutu, skor = cikti[:4].T, cikti[4:]
    si, ki = torch.nonzero(skor > esik, as_tuple=True)
    s = skor[si, ki]
    if len(s) > ham:
        top = s.topk(ham).indices
        si, ki, s = si[top], ki[top], s[top]
    b = kutu[ki]
    xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    tut = torchvision.ops.batched_nms(xyxy, s, si, iou)[:maks]
    return xyxy[tut], s[tut], si[tut]
