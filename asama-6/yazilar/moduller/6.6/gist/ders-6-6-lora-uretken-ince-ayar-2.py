def birlestir(model, olcek=1.0):
    """W = W0 + olcek (alpha/r) B A; LoRALinear'ları düz nn.Linear'a çevirip kopya döndürür."""
    k = copy.deepcopy(model)
    for ad, m in lora_modulleri(k):
        lin = nn.Linear(m.taban.in_features, m.taban.out_features).to(m.taban.weight.device, m.taban.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(m.taban.weight + olcek * m.delta())
            lin.bias.copy_(m.taban.bias)
        ana, _, son = ad.rpartition(".")
        setattr(k.get_submodule(ana), son, lin)
    return k


def coklu_birlestir(taban, lora_listesi):
    """lora_listesi: [(lora_model, sinif_indeksi, olcek)]; W = W0 + sum_i s_i dW_i; gömme satırı sınıfından alınır."""
    k = copy.deepcopy(taban)
    mod = dict(k.named_modules())
    for lm, sinif, olcek in lora_listesi:
        for ad, d in delta_sozluk(lm).items():
            with torch.no_grad():
                mod[ad].weight.add_(olcek * d)
        with torch.no_grad():
            k.y_gom.weight[sinif] = lm.y_gom.weight[sinif]
    return k
