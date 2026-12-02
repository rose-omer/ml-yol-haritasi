import torch
model = torch.nn.Linear(10, 1)
# Adam: lr, betas, eps makaledeki varsayılanlarla aynıdır
opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
# RMSProp: PyTorch'ta alpha = rho; varsayılan alpha=0.99, lr=0.01
opt2 = torch.optim.RMSprop(model.parameters(), lr=1e-2, alpha=0.99, eps=1e-8)
# AdaGrad
opt3 = torch.optim.Adagrad(model.parameters(), lr=1e-2)
