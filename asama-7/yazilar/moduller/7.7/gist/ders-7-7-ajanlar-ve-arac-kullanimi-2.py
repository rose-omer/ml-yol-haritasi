def guvenli_hesapla(ifade):
    """Aritmetik ifadeyi AST ile değerlendirir; eval() kullanılmaz, yalnız izinli düğümler."""
    s = ifade.strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)                    # Türkçe ondalık virgül

    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ValueError("üs çok büyük")
            return OPS[type(n.op)](a, b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FONK \
                and len(n.args) == 1 and not n.keywords:
            return FONK[n.func.id](ev(n.args[0]))
        raise ValueError("izin verilmeyen ifade")

    return ev(ast.parse(s, mode="eval").body)
