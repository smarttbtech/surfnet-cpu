// CPU equivalent of GPUChunkCache.keys_for(..., margin=0.) and sample on float64 xyz.
// xy[z] are already in the source convention ZYX. Inputs are contiguous. Never contract multiply-add.
#include <cstdint>
#include <cmath>
#include <algorithm>
extern "C" int keys(const double* q, int n, int d, int h, int w, unsigned char* marked) {
    int const grid[]={d,h,w};
    for(int i=0;i<n;++i){
        int lo[3],hi[3];
        for(int a=0;a<3;++a){
            double x=q[3*i+a];
            if(!(x>-1e8 && x<1e8))return 1;
            lo[a]=std::clamp(int(std::floor(x/128.)),0,grid[a]-1);
            hi[a]=std::clamp(int(std::floor((x+1.)/128.)),0,grid[a]-1);
        }
        for(int z=lo[0];z<=hi[0];++z)for(int y=lo[1];y<=hi[1];++y)for(int x=lo[2];x<=hi[2];++x)
            marked[(z*h+y)*w+x]=1;
    }
    return 0;
}
extern "C" int interpolate(const double* q, int n, int d, int h, int w, const int32_t* table,
                             const unsigned char* slots,int capacity, float* out,int threads) {
    int gh=(h+127)/128,gw=(w+127)/128;
    int bad=0;
    #pragma omp parallel for reduction(|:bad) schedule(static) num_threads(threads)
    for(int i=0;i<n;++i) {
        double dz=q[i*3],dy=q[i*3+1],dx=q[i*3+2];
        if(!(dz>-1e8 && dz<1e8 && dy>-1e8 && dy<1e8 && dx>-1e8 && dx<1e8)){bad=1;continue;}
        int bz=int(std::floor(dz)),by=int(std::floor(dy)),bx=int(std::floor(dx));
        float rz=float(dz-bz),ry=float(dy-by),rx=float(dx-bx),sum=0.f;
        for(int oz=0;oz<=1;++oz)for(int oy=0;oy<=1;++oy)for(int ox=0;ox<=1;++ox){
            int z=bz+oz,y=by+oy,x=bx+ox;
            if(z<0||y<0||x<0||z>=d||y>=h||x>=w)continue;
            int k=table[(((z>>7)*gh)+(y>>7))*gw+(x>>7)];
            if(k<0)continue;
            if(k>=capacity){bad=1;continue;}
            long pos=((long(k)*128+(z&127))*128+(y&127))*128+(x&127);
            float wz=oz?rz:1.f-rz,wy=oy?ry:1.f-ry,wx=ox?rx:1.f-rx;
            sum+=wz*wy*wx*float(slots[pos]);
        }
        out[i]=sum;
    }
    return bad;
}
