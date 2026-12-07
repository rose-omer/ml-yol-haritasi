// graf.cu — n küçük çekirdeği yakala, örnekle, oynat (bu makinede derlenmedi: nvcc yok)
__global__ void artir(float* x) { x[0] += 1.0f; }

int main() {
    float* x;  cudaMalloc(&x, sizeof(float));  cudaMemset(x, 0, sizeof(float));
    cudaStream_t s;  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);   // bloksuz akış
    cudaGraph_t graf;  cudaGraphExec_t gexec;

    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);   // 1. tanım: yakalamayı başlat
    for (int i = 0; i < 2000; ++i) artir<<<1, 1, 0, s>>>(x);   //    çekirdekler çalışmaz, kaydedilir
    cudaStreamEndCapture(s, &graf);                           //    graf hazır

    cudaGraphInstantiate(&gexec, graf, 0);                    // 2. örnekleme (CUDA 12+ imzası)
    cudaGraphLaunch(gexec, s);                                // 3. yürütme: 2000 çekirdek, tek çağrı
    cudaStreamSynchronize(s);

    cudaGraphExecDestroy(gexec);  cudaGraphDestroy(graf);
    cudaStreamDestroy(s);  cudaFree(x);
    return 0;
}
