def bas_ignored():
    import nncf
    return nncf.IgnoredScope(patterns=[r"/model\.23/dfl/.*", r"/model\.23/(Add|Add_1|Add_2|Sub|Sub_1|Div|Div_1|Mul_1|Mul_2)"])

def varyant_ayar(ad):
    import nncf
    P, M = nncf.QuantizationPreset.PERFORMANCE, nncf.QuantizationPreset.MIXED
    return {"A": dict(preset=P), "B": dict(preset=M), "C": dict(preset=M, ignored_scope=bas_ignored()),
            "D": dict(preset=P, ignored_scope=bas_ignored())}[ad]
