"""Compare procedural CT interpolation, cache residency and boundary keys."""
import numpy as np, torch, hashlib
from surfnet.volume import GPUChunkCache,ChunkSource
from cpu25 import fast_ct as c
class Procedural(ChunkSource):
    def shape(self,level):return [(261,259,257),(131,130,129)][level]
    def read(self,level,key):
        seed=8218+int(level)*1000+100*int(key[0])+10*int(key[1])+int(key[2])
        return np.random.default_rng(seed).integers(0,256,(128,)*3,dtype='u1')
def run():
    torch.set_num_threads(1)
    rng=np.random.default_rng(625243)
    c.build()
    for level in (1,0):
        src=Procedural();shape=src.shape(level)
        cache=GPUChunkCache(src,level,"cpu",27)
        random=rng.uniform(-2.,np.array(shape)+2.,size=(200013,3))
        boundary=np.array([[-1.,0.,0.],[128.,128.,128.],[128.-1e-12,128.+1e-12,127.99999997],[-1e-7,-3.3,1e4],[1e5,1e6,-530]])
        edge=np.array([-1.,-.01,0.,.01,126.99999997,127.,127.5,np.nextafter(128.,0.),128.,np.nextafter(128.,129.),128.125,129.,255.,256.,260.5])
        exact=np.stack(np.meshgrid(edge,edge,edge,indexing='ij'),axis=-1).reshape(-1,3)
        coords=torch.from_numpy(np.ascontiguousarray(np.concatenate([random,boundary,exact])))
        for query in (coords[:0],coords[:1],coords[:1000].reshape(10,100,3),coords):
            a=cache.keys_for(query,margin=0.)
            b=c.keys(cache,query)
            if not np.array_equal(a,b):raise AssertionError('key mismatch')
        for mode,keys in [('partial',a[::2]),('full',a)]:
            cache.ensure(keys)
            x=cache.sample(coords).numpy();y=c.sample(cache,coords).numpy()
            mismatch=int(np.count_nonzero(x.view('u4')!=y.view('u4')))
            print('level',level,mode,len(coords),'mismatches',mismatch,hashlib.sha256(y.tobytes()).hexdigest(),flush=True)
            assert not mismatch
if __name__=='__main__':run()
