"""Float64-input CPU path. Match GPUChunkCache corner order, precision, key set and edge semantics."""
import ctypes as ct, numpy as np, torch,tempfile,subprocess
from pathlib import Path
from functools import lru_cache
@lru_cache(maxsize=1)
def build():
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'cache.so'
        subprocess.run(['g++','-std=c++17','-ffp-contract=off','-fno-fast-math','-fopenmp','-march=native','-O3','-fPIC','-shared',str(Path(__file__).with_name('sample.cpp')),'-o',str(path)],check=True)
        lib=ct.CDLL(str(path));p=ct.c_void_p;i=ct.c_int
        lib.keys.argtypes=[p]+[i]*4+[p];lib.keys.restype=i
        lib.interpolate.argtypes=[p]+[i]*4+[p,p,i,p,i];lib.interpolate.restype=i
        return lib
def keys(cache,q):
    assert q.device.type=='cpu' and q.dtype==torch.float64 and q.is_contiguous()
    assert q.shape[-1]==3 and q.numel()<2000000000 and cache.C==128
    mark=np.zeros(cache.grid,dtype=np.uint8)
    if build().keys(q.data_ptr(),q.numel()//3,*cache.grid,mark.ctypes.data):raise ValueError('bad CT coordinates')
    return np.argwhere(mark)
def sample(cache,q):
    assert q.device.type=='cpu' and q.dtype==torch.float64 and q.is_contiguous()
    assert q.shape[-1]==3 and q.numel()<2000000000 and cache.C==128
    assert tuple(cache.table.shape)==tuple(cache.grid)==tuple((s+127)//128 for s in cache.shape)
    assert cache.table.dtype==torch.int32 and cache.table.is_contiguous() and cache.table.device.type=='cpu'
    assert cache.slots.dtype==torch.uint8 and cache.slots.is_contiguous() and cache.slots.device.type=='cpu'
    assert cache.slots.shape==(cache.capacity,128,128,128)
    out=torch.empty(q.shape[:-1],dtype=torch.float32)
    if build().interpolate(q.data_ptr(),q.numel()//3,*cache.shape,cache.table.data_ptr(),cache.slots.data_ptr(),cache.capacity,out.data_ptr(),torch.get_num_threads()):raise ValueError('bad coordinate or nonresident slot')
    return out
