def simule_sayfali(p, o, N, B):
    n_blok = N // B
    serbest = n_blok
    kuy = deque((int(i), int(p[i])) for i in range(len(p)))   # (kimlik, KV'si gereken token sayısı); önlenen başa döner
    cal = []                                                   # [kimlik, uzunluk, blok sayısı, üretilen]
    it, onleme, yeniden = 0, 0, 0
    top = dict(kul=0.0, bos_ic=0.0, serbest=0.0)
    batch, n_ol = 0, 0
    while kuy or cal:
        for r in list(cal):                                    # her çalışanın sıradaki token'ı için yer
            if r not in cal:
                continue
            gerek = -(-(r[1] + 1) // B)
            while gerek > r[2]:
                if serbest == 0:
                    v = cal[-1]                                # en son kabul edilen önlenir (FCFS'in tersi)
                    cal.remove(v)
                    serbest += v[2]
                    kuy.appendleft((v[0], v[1]))
                    onleme += 1
                    yeniden += v[1]
                    if v is r:
                        break
                    continue
                serbest -= 1
                r[2] += 1
        while kuy:
            i, L = kuy[0]
            gerek = -(-(L + 1) // B)
            if gerek > serbest:
                break
            kuy.popleft()
            serbest -= gerek
            uretilen = int(L - p[i]) if L >= p[i] else 0
            cal.append([i, L, gerek, uretilen])
        if kuy:
            kul = sum(r[1] for r in cal)
            blok = sum(r[2] for r in cal) * B
            top["kul"] += kul / N
            top["bos_ic"] += (blok - kul) / N
            top["serbest"] += serbest * B / N
            batch += len(cal)
            n_ol += 1
        it += 1
        for r in list(cal):
            r[1] += 1
            r[3] += 1
            if r[3] >= o[r[0]]:
                serbest += r[2]
                cal.remove(r)
    pay = {k: v / max(n_ol, 1) for k, v in top.items()}
    return it, batch / max(n_ol, 1), pay, onleme, yeniden
