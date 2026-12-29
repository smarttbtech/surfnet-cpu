"""Deterministic equivalence checks for the public entry point, including fallback and teardown."""
from cpu25 import accelerated
import torch,numpy as np
from surfnet.infer import bp
from surfnet.volume import GPUChunkCache
from tests.sampling import Procedural
def eq(x,y):
    if x.dtype!=y.dtype or x.shape!=y.shape or x.contiguous().numpy().tobytes()!=y.contiguous().numpy().tobytes():
        raise AssertionError('tensor bytes differ')
def run():
    solve=bp.solve;sample=GPUChunkCache.sample;keys=GPUChunkCache.keys_for
    torch.manual_seed(25111);torch.set_num_threads(1)
    count=0;elements=0
    with accelerated():
        for i in range(100):
            b,k,h,w=i%3+1,[2,3,7,9,13,39,41,161,256,17][i%10],2+i%9,2+(7*i)%13
            d=torch.randn(b,k,w,h).transpose(-1,-2)
            v=torch.rand(b,h,w)>(i%11)*.1
            if i%7==3:d.zero_()
            if i%5==1:d.masked_fill_(~v[:,None],float('nan'))
            dx,dy=torch.randn(b,h,w-1)*4,torch.randn(b,h-1,w)*4
            if i%7==1:dx=None
            if i%7==2:dy=None
            if i%7==5:dx.fill_(1.-5e-7);dy.fill_(-.000001)
            pin=torch.where(torch.rand(b,h,w)>.7,torch.rand(b,h,w)*(k-1),torch.nan) if i%3 else None
            args=(d,v,dx,dy,[0.,.3,.55,1.][i%4],i%10,i%8,[0.,.2,.5,.75,1.][i%5],pin)
            r=solve(*args);z=bp.solve(*args)
            for key in r:eq(r[key],z[key]);elements+=r[key].numel()
            count+=1
        print('PASS',count,'BP scenarios,',elements,'output elements',flush=True)
        for dt in (torch.float32,torch.float64):
            d=torch.randn(1,3,4,5,dtype=dt,requires_grad=True);v=torch.ones((1,4,5),dtype=torch.bool)
            a=solve(d,v,iters=2);b=bp.solve(d,v,iters=2)
            if not b['belief'].requires_grad:raise AssertionError
            eq(a['belief'].detach(),b['belief'].detach())
        cache=GPUChunkCache(Procedural(),1,'cpu',8)
        q=torch.rand(3,3,3101,dtype=torch.float64).transpose(1,2)*134-1
        for margin in (0.,1.,9.):
            a=keys(cache,q,margin);b=cache.keys_for(q,margin)
            np.testing.assert_array_equal(a,b)
        cache.ensure(a)
        for p in (q,q.float(),q[:0]):eq(sample(cache,p),cache.sample(p))
        print('PASS fallback, cache, non-contiguous input')
        try:
            with accelerated():raise AssertionError
        except RuntimeError as err:
            if 'already active' not in str(err):raise
    if bp.solve is not solve or GPUChunkCache.sample is not sample or GPUChunkCache.keys_for is not keys:raise AssertionError
    print('PASS teardown')
if __name__=='__main__':run()
