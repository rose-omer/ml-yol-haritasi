import torch.nn as nn

def ilklendir(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")   # std = sqrt(2/fan_in)
        nn.init.zeros_(m.bias)

model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
model.apply(ilklendir)

# çıkış katmanı: logit'ler ~0 olsun; başlangıç kaybı log(10) = 2.303 civarında çıksın
nn.init.normal_(model[-1].weight, std=0.01)
nn.init.zeros_(model[-1].bias)

# tanh için kazanç:  nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
