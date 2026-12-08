# ================================================================ 1
baslik("1. Elle örnek: T=3, d=4, h=2, d_k=2, bütün W = I, nedensel maske")
X = torch.tensor([[1., 0., 0., 1.],
                  [0., 1., 1., 0.],
                  [1., 1., 0., 0.]])[None]       # (1, 3, 4)
m2 = MultiHeadAttention(4, 2)
m1 = MultiHeadAttention(4, 1)
for m in (m1, m2):
    for lin in (m.W_q, m.W_k, m.W_v, m.W_o):
        nn.init.eye_(lin.weight)
M3 = nedensel_maske(3)
with torch.no_grad():
    Y2 = m2(X, maske=M3)
    A2 = m2.son_A[0]
    Y1 = m1(X, maske=M3)
    A1 = m1.son_A[0]
torch.set_printoptions(precision=4, sci_mode=False)
print("başlık 1 dikkat matrisi:\n", A2[0])
print("başlık 2 dikkat matrisi:\n", A2[1])
print("iki başlık çıktısı Y (W_O = I):\n", Y2[0])
print("tek başlık (d_k=4) dikkat matrisi:\n", A1[0])
print("tek başlık çıktısı:\n", Y1[0])
