"""Equivalent CPU operator for the pinned surfnet.infer.bp implementation. The model stays unchanged."""
from pathlib import Path
import tempfile,subprocess,ctypes as ct,torch
func=None
def build():
    global func
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'cpu.so'
        subprocess.run(['g++','-std=c++17','-ffp-contract=off','-fno-fast-math','-fopenmp','-march=native','-O3','-fPIC','-shared',str(Path(__file__).with_name('kern.cpp')),'-o',str(path)],check=True)
        lib=ct.CDLL(str(path));func=getattr(lib,'pass')
        func.argtypes=[ct.c_void_p]*4+[ct.c_int]*6+[ct.c_float]*5+[ct.c_void_p];func.restype=ct.c_int
def solve(D,valid,dx=None,dy=None,s=.3,tau=6.,iters=60,damp=.5,pin_label=None,compiled=False):
    from surfnet.infer.bp import BIG
    B,K,h,w=D.shape
    if D.device.type!='cpu' or D.dtype!=torch.float32 or not (1<K<=256 and h>1 and w>1) or D.numel()>15000000 or D.requires_grad:
        return original(D,valid,dx,dy,s,tau,iters,damp,pin_label,compiled)
    if func is None:build()
    assert valid.shape==(B,h,w) and valid.dtype==torch.bool and valid.device.type=='cpu'
    D=torch.where(valid[:,None],D,torch.zeros_like(D))
    lab=torch.arange(K).view(1,K,1,1)
    if pin_label is not None:
        pin=torch.isfinite(pin_label)&valid
        pin_cost=torch.where(lab==pin_label.nan_to_num(0).round().long()[:,None],0.,BIG)
        D=torch.where(pin[:,None],pin_cost.to(D.dtype),D)
    if dx is None:dx=torch.zeros((B,h,w-1))
    if dy is None:dy=torch.zeros((B,h-1,w))
    assert dx.shape==(B,h,w-1) and dy.shape==(B,h-1,w)
    assert dx.device.type==dy.device.type=='cpu' and D.shape==(B,K,h,w)
    if not all(torch.isfinite(j).all() for j in (D,dx,dy)):
        raise ValueError('Non-finite costs or edge offsets')
    air=[D.permute(0,2,3,1).contiguous(),valid.contiguous(),dx.float().contiguous(),dy.float().contiguous()]
    out=torch.empty_like(air[0])
    rc=func(*(a.data_ptr() for a in air),B,h,w,K,iters,min(9,torch.get_num_threads()),s,s*tau,damp,1-damp,BIG,out.data_ptr())
    if rc:raise RuntimeError(rc)
    bel=out.permute(0,3,1,2).contiguous()
    l=bel.argmin(1)
    b0=torch.gather(bel,1,l[:,None])[:,0]
    bm=torch.gather(bel,1,(l-1).clamp(0,K-1)[:,None])[:,0]
    bp=torch.gather(bel,1,(l+1).clamp(0,K-1)[:,None])[:,0]
    den=bm-2*b0+bp
    off=torch.where((den>1e-6)&(l>0)&(l<K-1),.5*(bm-bp)/den,torch.zeros_like(den))
    second=torch.where(lab==l[:,None],BIG,bel).amin(1)
    return dict(label=l.float()+off.clamp(-.5,.5),margin=second-b0,belief=bel)
def install():
    global original
    from surfnet.infer import bp
    if bp.solve is solve:return
    if func is None:build()
    original=bp.solve;bp.solve=solve
