"""CPU-only preprocessing for the pinned SurfNet v1 one-view, no-hint solve.

Use CompactInference in place of Inference with the V25 exact-stencil CPU
volume. The backend must read exactly zyx[:, mask] at both resolutions.
No global functions are replaced. This implementation does not support
training, CUDA, autocast or nonstandard networks.
"""
import ctypes as C
from pathlib import Path
import tempfile,hashlib,subprocess,inspect,types,functools
import torch,adapter
from surfnet import model
from surfnet.infer import engine as E
from surfnet.train import intensity

@functools.lru_cache(maxsize=1)
def build():
    pins=[(adapter,"10d2d75f4946d1ce40a38d989bcd6e6da8e9251345e5dd3c5119599ad0ba0323"),
          (E,'0851826b973a110735a90675fdbec5f7347fad72eee3bf5411148779df6e22b2'),
          (model,'e133883c628bc460c4481cd1cd84be3862a00b48c8b6af17609d0a0ec5d52c61')]
    for module,sha in pins:
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f'Unsupported version of {module.__name__}')
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'pack13.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fno-fast-math',
            '-fPIC','-shared','-fopenmp',str(Path(__file__).with_name('pack13.cpp')),'-o',str(path)],check=True)
        lib=C.CDLL(str(path));op=lib.pack13
        op.argtypes=[C.c_void_p]*5+[C.c_int]*3+[C.c_void_p]
        op.restype=C.c_int
        return op

def _cpu(a,shape,dtype):
    return (type(a) is torch.Tensor and a.layout==torch.strided and tuple(a.shape)==shape
            and a.dtype==dtype and a.device.type=='cpu' and not a.requires_grad
            and not a.is_neg() and not a.is_conj())

def _take(x,t):
    # The unmodified network reads its input through a non-inplace stem.
    return x if t==0 else E._tta_input(x,t)
def _one_view(f):
    # Local namespace for these two methods only. Keep the upstream no_grad wrapper.
    orig=inspect.unwrap(f)
    copy=types.FunctionType(orig.__code__,dict(orig.__globals__,_tta_input=_take),orig.__name__,
                           orig.__defaults__,orig.__closure__)
    return torch.no_grad()(copy)

class CompactInference(E.Inference):
    """For trusted CPU inference with exact-coordinate sampling and no hooks."""
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        if (type(self.vol) is not adapter.Vol or type(self.m) is not model.TwoStream or self.m.training or self.tta!=1 or self.amp is not None
            or torch.device(self.dev).type!='cpu' or torch.get_default_device().type!='cpu'
            or torch.is_autocast_enabled('cpu') or self.sp!=model.NetSpec() or self.sp!=self.m.spec
            or any(t.device.type!='cpu' or t.dtype!=torch.float32 for t in self.m.parameters())
            or any(not t.stem[0].weight.is_contiguous(memory_format=torch.channels_last_3d)
                   for t in (self.m.ctx,self.m.fine))):
            raise ValueError('CPU FP32, default two-stream network in eval mode and one view required')
        self.packer=build()
        self.packed=0
        self.fallback=0

    locate=_one_view(E.Inference.locate)
    refine=_one_view(E.Inference.refine)

    def _inputs(self,ct,ok,offs,masks,ax,kk,step,psig,khalf,pix=1):
        # The two unobserved hints are NaN with an empty mask, including their padded cells.
        # Derive the absent-channel values for each depth using the original code (negative zero too).
        n=160 if pix==1 else 80;side=n*pix;D=2*khalf+1
        if not ((D,side,pix) in ((97,160,1),(25,240,3)) and len(offs)==len(masks)==3
                and _cpu(kk,(D,),torch.float32) and _cpu(ax,(2,n,n),torch.float32)
                and _cpu(ct,(D,side,side),torch.float32) and _cpu(ok,(side,side),torch.bool)
                and all(_cpu(x,(n,n),torch.float32) for x in offs)
                and all(_cpu(x,(n,n),torch.bool) for x in masks)
                and not torch.is_autocast_enabled('cpu')
                and all(torch.isnan(o).all() and not m.any() for o,m in zip(offs[1:],masks[1:]))):
            self.fallback+=1
            return super()._inputs(ct,ok,offs,masks,ax,kk,step,psig,khalf,pix)
        rep=lambda x: x.repeat_interleave(pix,-2).repeat_interleave(pix,-1) if pix>1 else x
        ctn=intensity.normalise_eval(ct[None,None],ok[None,None,None])[0,0]
        pr=E._prompt(rep(offs[0]),rep(masks[0]),kk,step,psig,khalf)
        blank=E._prompt(offs[1][:1,:1],masks[1][:1,:1],kk,step,psig,khalf)[:,:,0,0]
        axp=rep(ax)*ok[None]
        raw=(ctn,pr,axp,ok,blank)
        dims=((D,side,side),(3,D,side,side),(2,side,side),(side,side),(3,D))
        if not all(_cpu(x,shape,torch.bool if i==3 else torch.float32) for i,(x,shape) in enumerate(zip(raw,dims))):
            raise RuntimeError('Unexpected CPU input format')
        buffers=[x.contiguous() for x in raw]
        out=torch.empty((1,13,D,side,side),device='cpu',dtype=torch.float32,memory_format=torch.channels_last_3d)
        rc=self.packer(*(x.data_ptr() for x in buffers),D,side,min(torch.get_num_threads(),64),out.data_ptr())
        if rc:raise RuntimeError('Could not pack 13 channels')
        self.packed+=1
        return out

    def _stack(self,Fp,Fn,V,r0,c0,n,p,fine):
        # Same grid. Only expand depth coordinates for sites accepted by valid_at.
        a=torch.arange(p*n,device=self.dev,dtype=torch.float64)
        if fine:a=(a-(p-1)/2)/p
        R,Cc=torch.meshgrid(r0+a,c0+a,indexing="ij")
        ok=E.valid_at(V,R,Cc)
        pos,nrm=E.bilinear(Fp,R,Cc),E.bilinear(Fn,R,Cc)
        nrm=nrm/torch.linalg.vector_norm(nrm,dim=-1,keepdim=True).clamp(min=1e-9)
        half=self.sp.fk if fine else self.sp.ck
        k=torch.arange(-half,half+1,device=self.dev,dtype=torch.float64)
        if not fine:k=k*2.
        q=pos[ok][None]+k[:,None,None]*nrm[ok][None]
        ct=torch.zeros((len(k),p*n,p*n),device=self.dev,dtype=torch.float32)
        if q.numel():
            zyx=q.flip(-1)
            if not fine:zyx=E.to_coarser(zyx)
            subset=torch.ones(q.shape[1],device=self.dev,dtype=torch.bool)
            ct[:,ok]=self.vol.sample(self.vol.fine if fine else self.vol.ctx,zyx,subset)
        return ct,ok
    def _ctx_stack(self,Fp,Fn,V,r0,c0,n):
        return self._stack(Fp,Fn,V,r0,c0,n,1,False)
    def _fine_stack(self,Fp,Fn,V,r0,c0,n,p=3):
        return self._stack(Fp,Fn,V,r0,c0,n,p,True)
