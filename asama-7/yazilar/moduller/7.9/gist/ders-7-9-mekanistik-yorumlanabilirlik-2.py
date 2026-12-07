# ---------------------------------------------------------------------------
# GPT-2 small, TransformerLens 4
# ---------------------------------------------------------------------------
def gpt2_yukle():
    from transformer_lens import TransformerBridge
    m = TransformerBridge.boot_transformers("gpt2", device=DEV)
    m.enable_compatibility_mode()      # LN ağırlıklarını katlar, yazan ağırlıkları ortalar (TL3 sayıları)
    m.eval()
    return m


def ln_norm(x):
    """LayerNorm'un yalnız normalleştirme kısmı (ağırlık ve sapma W_U'ya katlı): (x - ort) / sqrt(var + eps)."""
    x = x - x.mean(-1, keepdim=True)
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()


def logit_hesapla(model, x):
    return ln_norm(x) @ model.W_U + model.b_U


def son_konum(t):
    """(B, T, d) ya da (T, d) etkinleştirmenin son konumu -> (B, d)."""
    return t[:, -1] if t.ndim == 3 else t[-1][None]
