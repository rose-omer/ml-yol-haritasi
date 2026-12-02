def hat_numpy_out(gri, tamp):
    h, w = gri.shape
    p = np.pad(LUT[gri], 2, mode="reflect").astype(np.float32)
    yatay, dikey, tmp = tamp["yatay"], tamp["dikey"], tamp["tmp"]
    yatay.fill(0); dikey.fill(0)
    for j in range(5):
        np.multiply(p[:, j:j + w], K1[j], out=tmp)
        np.add(yatay, tmp, out=yatay)
    for i in range(5):
        np.multiply(yatay[i:i + h], K1[i], out=tmp[:h])
        np.add(dikey, tmp[:h], out=dikey)
    return np.where(np.rint(dikey) > ESIK, 255, 0).astype(np.uint8)
