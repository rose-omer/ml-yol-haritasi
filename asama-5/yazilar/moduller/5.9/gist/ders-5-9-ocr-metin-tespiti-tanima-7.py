import itertools
def B(p):
    out, prev = [], None
    for c in p:
        if c != prev and c != 0:
            out.append(c)
        prev = c
    return tuple(out)
for et in ((1, 1), (1,)):
    print(et, sum(0.5 ** 3 for p in itertools.product((0, 1), repeat=3) if B(p) == et))   # (1, 1) 0.125 / (1,) 0.75
