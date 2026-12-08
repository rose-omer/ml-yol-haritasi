CEKIRDEK = r"""
extern "C" __global__ void cipa_tablosu(float* tab, const int* meta, int nlev, int n_toplam)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_toplam) return;
    int ofs = 0, l = 0;
    for (; l < nlev; ++l) {                       // i hangi seviyede?
        int cnt = meta[2 * l] * meta[2 * l];
        if (i < ofs + cnt) break;
        ofs += cnt;
    }
    int g = meta[2 * l], adim = meta[2 * l + 1];
    int j = i - ofs, gy = j / g, gx = j - gy * g;
    tab[3 * i]     = gx + 0.5f;
    tab[3 * i + 1] = gy + 0.5f;
    tab[3 * i + 2] = (float)adim;
}

extern "C" __global__ void kutu_coz(const float* dist, const float* cls, const float* tab,
                                    float* kutu, float* skor, int* kimlik, int n, int nc, int toplam)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;      // idx = b * n + i
    if (idx >= toplam) return;
    int i = idx % n;
    float ax = tab[3 * i], ay = tab[3 * i + 1], s = tab[3 * i + 2];
    const float* d = dist + 4 * (long long)idx;
    kutu[4 * (long long)idx]     = (ax - d[0]) * s;
    kutu[4 * (long long)idx + 1] = (ay - d[1]) * s;
    kutu[4 * (long long)idx + 2] = (ax + d[2]) * s;
    kutu[4 * (long long)idx + 3] = (ay + d[3]) * s;
    const float* c = cls + (long long)idx * nc;
    float m = c[0];
    int k = 0;
    for (int j = 1; j < nc; ++j) if (c[j] > m) { m = c[j]; k = j; }
    skor[idx] = 1.0f / (1.0f + expf(-m));                  // sigmoid tekdüze: sigmoid(max) = max(sigmoid)
    kimlik[idx] = k;
}
"""
MOD = cp.RawModule(code=CEKIRDEK)
K_TAB = MOD.get_function("cipa_tablosu")
K_COZ = MOD.get_function("kutu_coz")
