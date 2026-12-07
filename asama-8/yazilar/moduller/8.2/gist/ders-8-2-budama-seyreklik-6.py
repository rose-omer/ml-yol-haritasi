def grup_kes(grup, tut):
    """Kanalları fiziksel olarak sil (yerinde)."""
    for conv, bn in grup["uretici"]:
        conv.weight = nn.Parameter(conv.weight.data[tut].clone())
        conv.out_channels = len(tut)
        bn.weight = nn.Parameter(bn.weight.data[tut].clone())
        bn.bias = nn.Parameter(bn.bias.data[tut].clone())
        bn.running_mean = bn.running_mean[tut].clone()
        bn.running_var = bn.running_var[tut].clone()
        bn.num_features = len(tut)
    for t in grup["tuketici"]:
        t.weight = nn.Parameter(t.weight.data[:, tut].clone())
        if isinstance(t, nn.Conv2d):
            t.in_channels = len(tut)
        else:
            t.in_features = len(tut)
