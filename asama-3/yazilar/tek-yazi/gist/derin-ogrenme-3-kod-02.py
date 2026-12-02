p = w * x          # p = w*x
z = p + b          # z = p + b
e = z - y          # e = z - y  (hata)
L = e ** 2         # L = e^2

dL = 1.0                 # dL/dL
de = dL * 2 * e          # L = e^2        -> yerel türev 2e
dz = de * 1.0            # e = z - y      -> d e/d z = 1
dy = de * (-1.0)         #                -> d e/d y = -1
dp = dz * 1.0            # z = p + b      -> d z/d p = 1
db = dz * 1.0            #                -> d z/d b = 1
dw = dp * x              # p = w*x        -> d p/d w = x
dx = dp * w              #                -> d p/d x = w
