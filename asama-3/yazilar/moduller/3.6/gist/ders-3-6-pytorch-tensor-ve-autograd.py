import torch

# ======================= 1. depolama (storage), şekil, adım (stride) =======================
print("== 1. storage, shape, stride ==")
x = torch.arange(12, dtype=torch.float32).reshape(3, 4)        # 0..11, (3, 4) şeklinde

def ozet(ad, t):
    # shape: boyutlar; stride: her eksende 1 adım atınca depoda kaç ELEMAN ilerlenir; offset: başlangıç
    print(f"{ad:10s} shape={tuple(t.shape)} stride={t.stride()} offset={t.storage_offset()} bitişik={t.is_contiguous()}")

ozet("x", x)
ozet("x.t()", x.t())                       # transpoze: yalnız stride yer değiştirir, veri kopyalanmaz
ozet("x[1]", x[1])                         # 2. satır: offset 4
ozet("x[:, 1]", x[:, 1])                   # 2. sütun: stride 4 (satır atlar)
ozet("x[:, ::2]", x[:, ::2])               # her ikinci sütun: stride 2
ozet("expand", torch.tensor([1.0, 2.0, 3.0]).expand(2, 3))   # genişletme: stride 0 (aynı veri tekrar okunur)

# ======================= 2. view ve kopya =======================
print("== 2. view ve kopya ==")
t = x.t()
print("t, x ile aynı depoyu paylaşır:", t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
v = x.view(2, 6)                           # view: yeni şekil/stride, AYNI depo
v[0, 0] = 100.0                            # view üzerinden yazmak x'i değiştirir
print("view üzerinden yazdım, x[0,0] =", x[0, 0].item())
x[0, 0] = 0.0                              # eski değere dön
try:
    t.view(12)                             # t'nin adımları tek eksene birleştirilemez
except RuntimeError:
    print("t.view(12) hata verdi: adımlar birleştirilemez")
r = t.reshape(12)                          # reshape: mümkünse view, değilse kopya (burada kopya)
print("reshape kopya yaptı mı:", r.untyped_storage().data_ptr() != x.untyped_storage().data_ptr())
c = t.contiguous()                         # bitişik düzene kopyalar
print("contiguous:", c.stride(), c.is_contiguous())
adres = t.storage_offset() + 2 * t.stride(0) + 1 * t.stride(1)   # t[2,1] için adres formülü
print("t[2,1] adresi:", adres, " değer:", t[2, 1].item(), " depodaki:", x.flatten()[adres].item())

# ======================= 3. dtype ve device =======================
print("== 3. dtype ve device ==")
a = torch.tensor([1, 2, 3])                # Python int  -> int64
b = torch.tensor([1.0, 2.0, 3.0])          # Python float -> float32 (varsayılan)
print(a.dtype, b.dtype, (a + b).dtype, (a / 2).dtype, b.device)
print(a.element_size(), b.element_size(), b.half().element_size())

# ======================= 4. requires_grad, grad_fn, yaprak, backward =======================
print("== 4. graf ve backward ==")
w = torch.tensor(3.0, requires_grad=True)
bs = torch.tensor(1.0, requires_grad=True)
xs = torch.tensor(2.0)                     # girdi: gradyan istenmiyor
z = w * xs + bs                            # graf burada kurulur (dinamik: her çalıştırmada yeniden)
L = z ** 2
print("z =", z.item(), " L =", L.item())
print("yaprak mı (w, xs, z, L):", w.is_leaf, xs.is_leaf, z.is_leaf, L.is_leaf)
print("grad_fn:", type(z.grad_fn).__name__, type(L.grad_fn).__name__)
L.backward()                               # dL/dw, dL/db yapraklarda .grad içine yazılır
print("dL/dw =", w.grad.item(), " dL/db =", bs.grad.item(), " xs.grad =", xs.grad)

# gradyan birikimi
w = torch.tensor(1.0, requires_grad=True)
for i in range(3):
    (w * 2).backward()                     # her seferinde yeni graf; .grad üzerine EKLENİR
    print("adım", i, "w.grad =", w.grad.item())
w.grad.zero_()                             # yerinde sıfırla
print("zero_ sonrası:", w.grad.item())

# skaler olmayan çıktı ve retain_graph
a = torch.tensor([1.0, 2.0], requires_grad=True)
y = a * a
try:
    y.backward()                           # vektör çıktı: bir "gradient" (vektör-Jacobian için v) gerekir
except RuntimeError as e:
    print("skaler değil hatası:", "scalar outputs" in str(e))
y.backward(torch.ones_like(y))             # v = (1, 1): a.grad = J^T v = 2a
print("a.grad =", a.grad.tolist())
a.grad = None                              # None'a çek (zero_grad(set_to_none=True) bunu yapar)
s = (a * a).sum()
s.backward(retain_graph=True)              # grafı sakla: saklanan tensörler silinmez
s.backward()                               # ikinci geri geçiş: gradyanlar birikir
print("iki backward sonrası a.grad =", a.grad.tolist())
try:
    s.backward()                           # saklanan tensörler artık silindi
except RuntimeError as e:
    print("üçüncü backward hatası:", "second time" in str(e))
a.grad = None
u = a * 3                                  # yaprak olmayan ara tensör
print("u yaprak mı:", u.is_leaf)
u.retain_grad()                            # yaprak olmayan tensörün .grad'ı için gerekir
u.sum().backward()
print("u.grad =", u.grad.tolist(), " a.grad =", a.grad.tolist())

# ======================= 5. no_grad, detach, inference_mode, yerinde işlem =======================
print("== 5. no_grad, detach, inference_mode, yerinde işlem ==")
x1 = torch.ones(3, requires_grad=True)
with torch.no_grad():
    y1 = x1 * 2                            # graf kurulmaz
d = x1.detach()                            # aynı depo, gradyan takibi yok
with torch.inference_mode():
    y2 = x1 * 2                            # no_grad'den de hafif; sonuç "inference tensörü"
print(y1.requires_grad, d.requires_grad, y2.requires_grad, y2.is_inference())
d[0] = 5.0                                 # detach edilen tensör depoyu paylaşır
print("detach depo paylaşır, x1 =", x1.tolist())

a2 = torch.tensor([0.5, 1.0], requires_grad=True)
b2 = a2.exp()                              # exp geri geçişte ÇIKTIYI kullanır (d exp = exp)
print("sürüm:", b2._version)
b2.add_(1)                                 # yerinde değişim: sürüm sayacı artar
print("sürüm:", b2._version)
try:
    b2.sum().backward()                    # saklanan sürüm 0, şimdiki sürüm 1: hata
except RuntimeError as e:
    print("sürüm hatası:", "modified by an inplace operation" in str(e))
try:
    a2.add_(1)                             # gradyan isteyen yaprağı yerinde değiştirmek yasak
except RuntimeError as e:
    print("yaprakta yerinde işlem hatası:", "leaf Variable" in str(e))

# ======================= 6. özel autograd.Function ve gradcheck =======================
print("== 6. özel Function ve gradcheck ==")
class Kare(torch.autograd.Function):
    @staticmethod
    def forward(x):                        # PyTorch 2.0+: ctx'siz biçim
        return x * x

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)           # geri geçişte lazım olan tensörleri buraya koy

    @staticmethod
    def backward(ctx, grad_cikti):         # grad_cikti = dL/dy; dönen = dL/dx (vektör-Jacobian çarpımı)
        (x,) = ctx.saved_tensors
        return grad_cikti * 2 * x          # y = x^2  =>  dy/dx = 2x (eleman bazlı)

class YanlisKare(torch.autograd.Function):
    @staticmethod
    def forward(x):
        return x * x

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)

    @staticmethod
    def backward(ctx, grad_cikti):
        (x,) = ctx.saved_tensors
        return grad_cikti * 3 * x          # kasıtlı hata: 2x yerine 3x

class OlcekliKare(torch.autograd.Function):
    @staticmethod
    def forward(x, k):                     # k tensör değil: sayı
        return k * x * x

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, k = inputs
        ctx.save_for_backward(x)
        ctx.k = k                          # tensör olmayanlar doğrudan ctx üzerine konur

    @staticmethod
    def backward(ctx, grad_cikti):
        (x,) = ctx.saved_tensors
        return grad_cikti * 2 * ctx.k * x, None   # girdi başına bir değer: x için gradyan, k için None

xd = torch.tensor([1.5, -2.0, 0.5], dtype=torch.double, requires_grad=True)   # gradcheck için double
print("gradcheck(Kare):", torch.autograd.gradcheck(Kare.apply, (xd,), eps=1e-6, atol=1e-4))
print("gradcheck(YanlisKare):", torch.autograd.gradcheck(YanlisKare.apply, (xd,), raise_exception=False))
OlcekliKare.apply(xd, 3.0).sum().backward()
print("OlcekliKare x.grad =", xd.grad.tolist())

# ======================= 7. dispatcher'a kısa bakış =======================
print("== 7. dispatcher ==")
print(torch.ops.aten.add.Tensor(torch.ones(2), torch.ones(2)).tolist())   # torch.add'in altındaki operatör
