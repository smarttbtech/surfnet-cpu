// Channel-last packing for V26, using only precomputed Float32 samples. No reductions.
#include <cstdint>
#include <cstddef>
extern "C" int pack13(const float *ct, const float *prompt, const float *axis,
                      const std::uint8_t *valid, const float *blank,
                      int depth, int side, int threads, float *out) {
    if (!ct || !prompt || !axis || !valid || !blank || !out || threads<1 || threads>64 ||
        !((depth==97 && side==160)||(depth==25 && side==240))) return 1;
    const int plane=side*side,N=depth*plane;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int d=0;d<depth;d++) {
        const float u=blank[d],v=blank[depth+d],w=blank[2*depth+d];
        for (int j=0;j<plane;j++) {
            const int k=d*plane+j;
            float* dst=out+13*k;
            dst[0]=ct[k]; dst[1]=prompt[k]; dst[2]=prompt[N+k]; dst[3]=prompt[2*N+k];
            dst[4]=u; dst[5]=v; dst[6]=w; dst[7]=u; dst[8]=v; dst[9]=w;
            dst[10]=float(valid[j]); dst[11]=axis[j]; dst[12]=axis[plane+j];
        }
    }
    return 0;
}
