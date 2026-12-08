def sec(logit, mod, T, top_p, gen):
    if mod == "greedy":
        return logit.argmax(-1, keepdim=True)
    p = g12.isle(logit, T=T, top_p=top_p).float()
    return torch.multinomial(p, 1, generator=gen)


@torch.no_grad()
def uret(model, ids, n, mod="greedy", T=1.0, top_p=None, gen=None, onbellekli=True, logit_kaydi=None):
    """ids (B, L) -> (B, L+n). onbellekli=True: ön doldurma bir ileri geçiş, sonra adım başına tek token."""
    model.eval()
    if onbellekli:
        onb = model.onbellek_kur(ids.size(0), ids.size(1) + n)
        logit = model(ids, onb=onb)[:, -1].float()
    for i in range(n):
        if not onbellekli:
            logit = model(ids)[:, -1].float()
        if logit_kaydi is not None:
            logit_kaydi.append(logit.clone())
        sonraki = sec(logit, mod, T, top_p, gen)
        ids = torch.cat([ids, sonraki], dim=1)
        if onbellekli and i < n - 1:
            logit = model(sonraki, onb=onb)[:, -1].float()
    return ids
