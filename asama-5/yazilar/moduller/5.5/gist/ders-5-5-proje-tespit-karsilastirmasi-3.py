        lg = o.logits.float(); bx = o.pred_boxes.float()
        C = lg.shape[-1]
        s, idx = lg.sigmoid().flatten(1).topk(300, dim=1)
        q, c = idx // C, idx % C
        sonuc = []
        for j in range(lg.shape[0]):
            b = bx[j][q[j]]
            xy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], -1) * BOY
