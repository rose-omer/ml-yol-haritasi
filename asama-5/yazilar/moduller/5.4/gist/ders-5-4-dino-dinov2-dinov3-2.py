import torch, torch.nn.functional as F
gt, c = torch.tensor([0.6, 0.2, 0.0]).double(), torch.tensor([0.2, 0.0, 0.0]).double()
Pt = F.softmax((gt - c) / 0.2, 0)
gs = torch.tensor([0.0, 0.5, 0.0]).double().requires_grad_(True)   # gs / 0.5 = (0, 1, 0)
Ps = F.softmax(gs / 0.5, 0)
H = -(Pt * Ps.log()).sum(); H.backward()
h = -(Pt * Pt.log()).sum()
print(Pt, Ps, H.item(), h.item(), (H - h).item(), gs.grad)
# H = 1.3067, h = 0.8324, KL = 0.4743, grad = (-0.9066, 0.6628, 0.2438)
