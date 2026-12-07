# ================================================================ 4
baslik("4. Nedensel maske: üst üçgen -inf, softmax'ta tam sıfır")
S = torch.randn(4, 4)
Sm = S.masked_fill(~nedensel_maske(4), float("-inf"))
print("maskeli skor:\n", Sm)
P = torch.softmax(Sm, -1)
print("softmax:\n", P)
print("üst üçgen tam olarak 0 mı?", bool((P.triu(1) == 0).all()),
      "| satır toplamları:", P.sum(-1))
