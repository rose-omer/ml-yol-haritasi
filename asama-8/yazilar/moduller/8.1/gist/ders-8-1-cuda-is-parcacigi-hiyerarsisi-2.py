// vektor_topla.cu — derle: nvcc -O3 -arch=sm_120 vektor_topla.cu -o vektor_topla
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

// Her CUDA API çağrısının dönüş kodunu denetle; hata varsa dosya/satır ile çık.
#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(1); } } while (0)

__device__ int kuresel_indis_1b() { return blockIdx.x * blockDim.x + threadIdx.x; }

__global__ void vektor_topla(const float* a, const float* b, float* c, int n) {
    int i = kuresel_indis_1b();
    if (i < n) c[i] = a[i] + b[i];               // sınır denetimi
}

int main() {
    const int n = 1000003;
    const size_t bayt = n * sizeof(float);
    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; ++i) { h_a[i] = 0.5f * i; h_b[i] = 2.0f; }

    float *d_a, *d_b, *d_c;                       // cihaz işaretçileri
    CUDA_CHECK(cudaMalloc(&d_a, bayt));
    CUDA_CHECK(cudaMalloc(&d_b, bayt));
    CUDA_CHECK(cudaMalloc(&d_c, bayt));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bayt, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bayt, cudaMemcpyHostToDevice));

    const int B = 256;
    const int G = (n + B - 1) / B;                // tavan bölme: 3907
    vektor_topla<<<G, B>>>(d_a, d_b, d_c, n);    // eşzamansız: hemen döner
    CUDA_CHECK(cudaGetLastError());               // başlatma hatası (ör. B > 1024)
    CUDA_CHECK(cudaDeviceSynchronize());          // yürütme hatası burada görünür

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bayt, cudaMemcpyDeviceToHost));
    int hata = 0;
    for (int i = 0; i < n; ++i) hata += (h_c[i] != h_a[i] + h_b[i]);
    std::printf("G=%d B=%d hatali eleman=%d\n", G, B, hata);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
    return 0;
}
