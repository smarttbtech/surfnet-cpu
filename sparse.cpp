// CPU inference only. Same solve ABI and FP32 ordering as the private V25 kernel.
// Implements the message update in Nestorovic's SurfNet (MIT, see LICENSE).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
struct Run {
    float fraction;
    uint8_t first, last, source, reserved;
};
static_assert(sizeof(Run)==8);
struct Edge { int target, begin, end; };
static thread_local int64_t scratch, span_count;
template<class T> int64_t bytes(const std::vector<T>& x) {
    return static_cast<int64_t>(x.capacity())*sizeof(T);
}
}
extern "C" int64_t last_bytes() { return scratch; }
extern "C" int64_t last_spans() { return span_count; }

extern "C" int pass(const float *cost,const uint8_t *valid,const float *dx,const float *dy,
    int B,int H,int W,int K,int steps,int threads,float s,float cap,float damp,float inv,float big,float *out) {
    scratch=0; span_count=0;
    if (!cost || !valid || !dx || !dy || !out || K<2 || K>256 || B<1 ||
        H<2 || W<2 || steps<0 || threads<1 || threads>64 ||
        B>15000000/K/H/W) return 1;
    const int N=B*H*W, D=4*K;
    const int off[4]={1,-1,W,-W};
    try {
        std::vector<int> id(N,-1);
        int M=0;
        for(int p=0;p<N;p++) if(valid[p]) id[p]=M++;
        std::vector<int> node(M);
        for(int p=0;p<N;p++){
            if(valid[p]) node[id[p]]=p;
            else for(int j=0;j<K;j++)out[p*K+j]=cost[p*K+j]+0.f;
        }
        std::vector<Edge> plan(4*M,Edge{-1,0,0});
        std::vector<Run> runs;
        runs.reserve(4*M);
        // Keep the *rounded* per-label displacement. Its fractional part can
        // change as the index grows, so one weight per edge is insufficient.
        for(int u=0;u<M;u++){
            int p=node[u], col=p%W,row=(p/W)%H;
            for(int d=0;d<4;d++){
                if((d==0&&col==W-1)||(d==1&&!col)||(d==2&&row==H-1)||(d==3&&!row))continue;
                int dest=id[p+off[d]];
                if(dest<0)continue;
                int adr=d<2?(p/W)*(W-1)+col-(d&1):p-(p/(H*W))*W-(d&1)*W;
                float shift=(d<2?dx[adr]:dy[adr])*(d%2?-1.f:1.f);
                // Finite double shifts may overflow to +/-inf in the caller's
                // FP32 conversion. V25 treats those as entirely out of range.
                if(std::isnan(shift))return 3;
                Edge& e=plan[u*4+d];
                e.target=dest*D+d*K;
                e.begin=int(runs.size());
                for(int j=0;j<K;j++){
                    float r=j+shift;
                    if(r<0||r>=K)continue;
                    int k=int(r);
                    float f=r-k;
                    if(k==K-1&&f>=1.e-6f)continue;
                    if(int(runs.size())>e.begin) {
                        auto &last=runs.back();
                        if(last.last+1==j && k-j==int(last.source)-int(last.first)
                           && f==last.fraction && std::signbit(f)==std::signbit(last.fraction)){
                            last.last=uint8_t(j);
                            continue;
                        }
                    }
                    runs.push_back(Run{f,uint8_t(j),uint8_t(j),uint8_t(k),0});
                }
                e.end=int(runs.size());
            }
        }
        // Allocate the two message buffers after run-vector growth is complete.
        std::vector<float> a(M*D,0.f), b(M*D,0.f);
        span_count=runs.size();
        scratch=bytes(a)+bytes(b)+bytes(plan)+bytes(id)+bytes(node)+bytes(runs);
        float bias[256];
        for(int j=0;j<K;j++)bias[j]=s*j;
        #pragma omp parallel num_threads(threads)
        {
            float belief[256],h[256],m[257],z[256];
            for(int t=0;t<steps;t++){
                const float *old=(t&1?b:a).data();
                float *next=(t&1?a:b).data();
                #pragma omp for schedule(static)
                for(int u=0;u<M;u++){
                    const float *cur=old+u*D;
                    const float *c=cost+node[u]*K;
                    for(int j=0;j<K;j++)belief[j]=c[j]+cur[j]+cur[K+j]+cur[2*K+j]+cur[3*K+j];
                    for(int d=0;d<4;d++){
                        const Edge e=plan[4*u+d];
                        if(e.target<0)continue;
                        const float *from=cur+K*(d^1);
                        float best=INFINITY,lo=INFINITY;
                        for(int j=0;j<K;j++){
                            float r=belief[j]-from[j];
                            h[j]=r;lo=std::min(lo,r);best=std::min(best,r-bias[j]);m[j]=best+bias[j];
                        }
                        float hi=lo+cap;best=INFINITY;
                        for(int j=K-1;j>=0;j--){
                            best=std::min(best,h[j]+bias[j]);m[j]=std::min(hi,std::min(m[j],best-bias[j]));
                        }
                        m[K]=m[K-1];
                        std::fill_n(z,K,big);
                        for(int q=e.begin;q<e.end;q++){
                            const Run run=runs[q];
                            const float f=run.fraction;
                            const float* src=m+run.source;
                            float* dst=z+run.first;
                            for(int j=0;j<=int(run.last)-int(run.first);j++)
                                dst[j]=(1.f-f)*src[j]+f*src[j+1];
                        }
                        lo=INFINITY;
                        for(int j=0;j<K;j++)lo=std::min(lo,z[j]);
                        int v=e.target;
                        for(int j=0;j<K;j++)next[v+j]=damp*old[v+j]+inv*(z[j]-lo);
                    }
                }
            }
            const float *end=(steps&1?b:a).data();
            #pragma omp for schedule(static)
            for(int u=0;u<M;u++){
                const float *cur=end+u*D;
                int base=node[u]*K;
                for(int j=0;j<K;j++)out[base+j]=cost[base+j]+cur[j]+cur[K+j]+cur[2*K+j]+cur[3*K+j];
            }
        }
    } catch(...) {return 2;}
    return 0;
}
