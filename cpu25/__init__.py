"""Opt-in CPU inference for a pinned SurfNet version. No change until the context is entered."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
import hashlib,threading,math,shutil,torch,sys
from . import schnell,fast_ct

_BP="9dc0dd44eb570f303ea0440b57ba4e597a40dfffec9d935fad6dc5c190a8051a"
_VOL="d660fa9692f04f23a6f4ecf5bf48e7843e9bbfc7ce6e552faa0506f0a05360d1"
_lock=threading.Lock()
def _check(mod,expected):
    if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()!=expected:
        raise RuntimeError("Unsupported SurfNet version in "+str(mod.__file__))
def _cpu(x):
    return (type(x) is torch.Tensor and x.layout==torch.strided and x.device.type=="cpu"
            and not x.requires_grad and not x.is_neg() and not x.is_conj())
def _ok(D,valid,dx,dy,s,tau,iters,damp,pin_label):
    if not (_cpu(D) and D.ndim==4 and D.dtype==torch.float32 and 0<D.numel()<=15000000):return False
    b,k,h,w=D.shape
    if not (2<=k<=256 and h>1 and w>1 and _cpu(valid) and valid.dtype==torch.bool and tuple(valid.shape)==(b,h,w)):return False
    if not all(type(y) in (float,int) and math.isfinite(y) and 0<=y<=1e5 for y in (s,tau,damp)):return False
    if not (damp<=1 and type(iters) is int and 0<=iters<=100000):return False
    if torch.get_default_device().type!='cpu' or torch.is_autocast_enabled("cpu"):return False
    for a,sh in [(dx,(b,h,w-1)),(dy,(b,h-1,w)),(pin_label,(b,h,w))]:
        if a is not None and not (_cpu(a) and tuple(a.shape)==sh and a.dtype in (torch.float32,torch.float64)):return False
    return True
def _bounds(c,q):
    if not (_cpu(q) and q.dtype==torch.float64 and q.ndim>=1 and q.shape[-1]==3 and q.numel()<2000000000):return False
    if not (c.C==128 and len(c.grid)==len(c.shape)==3 and 0<c.capacity<2**31 and math.prod(c.grid)<2**30
            and all(0<x<100000000 for x in c.shape) and tuple(c.grid)==tuple((x+127)//128 for x in c.shape)):return False
    if not (_cpu(c.table) and c.table.is_contiguous() and c.table.dtype==torch.int32 and tuple(c.table.shape)==tuple(c.grid)
            and _cpu(c.slots) and c.slots.is_contiguous() and c.slots.dtype==torch.uint8 and c.slots.shape==(c.capacity,128,128,128)):return False
    return torch.get_default_device().type=='cpu' and not torch.is_autocast_enabled("cpu")
@contextmanager
def accelerated(*,messages=True,sampling=True):
    """Temporarily dispatch eligible calls. Intended for one inference process without other threads changing code."""
    from surfnet.infer import bp
    from surfnet import volume
    if not _lock.acquire(False):raise RuntimeError('CPU25 context already active')
    try:
        if not (sys.platform.startswith('linux') and sys.maxsize>2**32 and shutil.which('g++')):
            raise RuntimeError('A 64-bit Linux runtime and g++ with OpenMP are required')
        with ExitStack() as stack:
            if messages:
                _check(bp,_BP)
                ref=bp.solve
                if ref.__module__!=bp.__name__:raise RuntimeError('bp.solve has already been modified')
                if schnell.func is None:schnell.build()
                def solve(D,valid,dx=None,dy=None,s=.3,tau=6.,iters=60,damp=.5,pin_label=None,compiled=False):
                    a=(D,valid,dx,dy,s,tau,iters,damp,pin_label)
                    if _ok(*a):
                        try:return schnell.solve(*a,compiled)
                        except ValueError:pass
                    return ref(*a,compiled)
                stack.enter_context(patch.object(bp,'solve',solve))
            if sampling:
                _check(volume,_VOL)
                cls=volume.GPUChunkCache
                oldsample,oldkeys=cls.sample,cls.keys_for
                if any(f.__module__!=volume.__name__ for f in (oldsample,oldkeys)):raise RuntimeError('cache already modified')
                fast_ct.build()
                def sample(self,pts):
                    if _bounds(self,pts):
                        return fast_ct.sample(self,pts.contiguous())
                    return oldsample(self,pts)
                def keys_for(self,pts,margin=1.):
                    if margin==0 and _bounds(self,pts):
                        return fast_ct.keys(self,pts.contiguous())
                    return oldkeys(self,pts,margin)
                stack.enter_context(patch.object(cls,'sample',sample))
                stack.enter_context(patch.object(cls,'keys_for',keys_for))
            yield
    finally:
        _lock.release()
