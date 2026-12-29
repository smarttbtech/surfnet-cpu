// CPU implementation of the message iteration in Nestorovic's surfnet/infer/bp.py (MIT).
// Synchronous double buffering. Preserve the float32 reduction and interpolation order.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
using std::vector;
extern "C" int pass(const float *cost,const uint8_t *valid,const float *dx,const float *dy,
    int B,int H,int W,int K,int steps,int threads,float s,float cap,float damp,float inv,float big,float *out){
  if(K<2||K>256||B<1||H<2||W<2||steps<0||threads<1)return 1;
  const int N=B*H*W, D=4*K;
  try {
    vector<float> a(N*D,0),b(N*D,0),w(N*D);
    vector<int16_t> idx(N*D,-1);
    vector<int> tgt(4*N,-1);
    float bias[256];for(int j=0;j<K;j++)bias[j]=s*j;
    const int off[4]={1,-1,W,-W};
    #pragma omp parallel num_threads(threads)
    {
      float belief[256],h[256],m[256],z[256];
      #pragma omp for schedule(static)
      for(int p=0;p<N;p++){
        if(!valid[p])continue;
        int col=p%W,row=(p/W)%H;
        for(int d=0;d<4;d++){
          if((d==0&&col==W-1)||(d==1&&!col)||(d==2&&row==H-1)||(d==3&&!row))continue;
          int dest=p+off[d];
          if(!valid[dest])continue;
          tgt[p*4+d]=dest;
          int adr=d<2?(p/W)*(W-1)+col-(d&1):p-(p/(H*W))*W-(d&1)*W;
          float shift=(d<2?dx[adr]:dy[adr])*(d%2?-1.f:1.f);
          int base=p*D+d*K;
          for(int j=0;j<K;j++){
            float r=j+shift;
            if(r<0||r>=K)continue;
            int k=(int)r;
            float f=r-k;
            if(k==K-1&&f>=1.e-6f)continue;
            idx[base+j]=k;w[base+j]=f;
          }
        }
      }
      for(int t=0;t<steps;t++){
        const float *old=(t&1?b:a).data();
        float *next=(t&1?a:b).data();
        #pragma omp for schedule(static)
        for(int p=0;p<N;p++){
          if(!valid[p])continue;
          const float *cur=old+p*D;
          for(int j=0;j<K;j++)belief[j]=cost[p*K+j]+cur[j]+cur[K+j]+cur[2*K+j]+cur[3*K+j];
          for(int d=0;d<4;d++){
            int dest=tgt[4*p+d];if(dest<0)continue;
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
            lo=INFINITY;int base=p*D+d*K;
            for(int j=0;j<K;j++){
              int i=idx[base+j];float f=w[base+j];
              float q=i<0?big:(1.f-f)*m[i]+f*m[std::min(i+1,K-1)];
              z[j]=q;lo=std::min(lo,q);
            }
            int v=dest*D+d*K;
            for(int j=0;j<K;j++)next[v+j]=damp*old[v+j]+inv*(z[j]-lo);
          }
        }
      }
      const float *end=(steps&1?b:a).data();
      #pragma omp for schedule(static)
      for(int p=0;p<N;p++){
        const float *cur=end+p*D;
        for(int j=0;j<K;j++)out[p*K+j]=cost[p*K+j]+cur[j]+cur[K+j]+cur[2*K+j]+cur[3*K+j];
      }
    }
  } catch(...){return 2;}
  return 0;
}
