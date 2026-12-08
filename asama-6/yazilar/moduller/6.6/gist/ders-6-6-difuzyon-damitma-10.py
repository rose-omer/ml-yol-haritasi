ADD = {}
for ad, kw in (("ADD (çekişmeli + damıtma)", {}),
               ("yalnız çekişmeli", dict(dist=False)),
               ("yalnız skor damıtma", dict(adv=False)),
               ("ADD, öğrenci rastgele ilk değer", dict(init="rastgele"))):
    t_bas = time.time()
    S = add_egit(**kw)
    ADD[ad] = {n: add_ornekle(S, Z_EV, n) for n in (1, 2, 4)}
    for n in (1, 2, 4):
        print(rapor(f"{ad}, {n} adım", ADD[ad][n]))
    print(f"  ({time.time() - t_bas:.0f} sn)")
print("lambda taraması (çekişmeli + damıtma; makale lambda = 2,5):")
for lam in (0.25, 2.5):
    S = add_egit(lam=lam)
    for n in (1, 4):
        print(rapor(f"lambda = {lam}, {n} adım", add_ornekle(S, Z_EV, n)))
