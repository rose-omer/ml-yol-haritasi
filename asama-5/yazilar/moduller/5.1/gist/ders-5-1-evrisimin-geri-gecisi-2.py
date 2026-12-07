x = torch.randn(1, 1, 7, 7, dtype=torch.float64, requires_grad=True)
w = torch.randn(1, 1, 3, 3, dtype=torch.float64, requires_grad=True)
y = F.conv2d(x, w, dilation=2)                 # (1, 1, 3, 3)
g = torch.randn_like(y)
(y * g).sum().backward()
dw = F.conv2d(x.detach(), g, stride=2)         # genişletme -> adım
wd = torch.zeros(1, 1, 5, 5, dtype=torch.float64)
wd[..., ::2, ::2] = w.detach()                 # W'yi genişlet
dx = F.conv2d(F.pad(g, (4, 4, 4, 4)), wd.flip(-1, -2))
print((dw - w.grad).abs().max(), (dx - x.grad).abs().max())   # ikisi de ~1e-16
