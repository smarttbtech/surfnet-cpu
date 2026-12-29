"""Run local CPU correction on an already registered SurfNet draft."""
from pathlib import Path
import numpy as np, json, hashlib, argparse, time, tempfile, shutil
from contextlib import ExitStack
from PIL import Image
import torch
from compatibility import check_upstream
from surfnet.common import tifxyz
from surfnet.common.geometry import grid_steps, grid_normals
from surfnet.infer import correct as co
from surfnet.volume import LocalZarrSource
from surfnet.model import TwoStream,NetSpec
from scipy.ndimage import distance_transform_edt
from preflight import preflight
from cpu25 import accelerated
from adapter import Vol

BASE_HASH = "eb46929fd0c478637d169e9eaa4ecd5f6e4926e44756787fb07b94dd5900ddb0"

def sha(path):
    with open(path,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def check(condition,text):
    if not condition:raise ValueError(text)
def mask(p,shape):
    with Image.open(p) as im:
        check(im.mode in ('1','L') and im.size==shape[::-1],'Need matching monochrome masks')
        a=np.array(im)
    check(np.isin(a,[0,1,255]).all(),'Mask must be binary')
    return a!=0
class StrictLocal(LocalZarrSource):
    def __init__(self,path):
        super().__init__(path)
        self.seen={}
    def read(self,level,key):
        x=super().read(level,key)
        if x is None:raise FileNotFoundError(f'Missing required CT block at level {level} ZYX {tuple(key)}')
        if x.shape!=(128,128,128) or x.dtype!=np.uint8:raise ValueError('Bad CT block')
        self.seen[(level,*map(int,key))]=digest(x)
        return x
def registration(vol):
    """Check the exact two-level voxel-centre convention used by SurfNet.to_coarser."""
    attr=vol/'.zattrs'
    check(attr.is_file(),'Need OME multiscale registration in volume.zarr/.zattrs')
    images=json.loads(attr.read_text()).get('multiscales',[])
    check(isinstance(images,list) and len(images)==1 and isinstance(images[0],dict),
          'Need a single registered OME multiscale image')
    img=images[0]
    axes=img.get('axes',[])
    check(isinstance(axes,list) and len(axes)==3 and all(isinstance(a,dict) and
          a.get('name')==name and a.get('type','space')=='space' and
          a.get('unit') in ('micrometer','um','µm') for a,name in zip(axes,'zyx')),
          'Need ZYX spatial axes in micrometres')
    levels=img.get('datasets',[])
    check(isinstance(levels,list) and len(levels)>=2,'Expected two registered CT levels')
    def affine(entry,label,optional=False):
        transforms=entry.get('coordinateTransformations',[])
        if optional and transforms==[]:return np.ones(3),np.zeros(3)
        check(isinstance(transforms,list) and all(isinstance(t,dict) for t in transforms)
              and [t.get('type') for t in transforms] in (['scale'],['scale','translation']),
              label+' requires one scale and optionally one following translation')
        def vector(t):
            values=t.get(t['type'])
            check(isinstance(values,list) and len(values)==3 and all(type(x) in (float,int) for x in values),
                  label+' requires a numeric ZYX triple')
            a=np.asarray(values,dtype=float)
            check(np.isfinite(a).all(),label+' transform must be finite')
            return a
        scale=vector(transforms[0])
        check((scale>0).all(),label+' scale must be positive')
        return scale,vector(transforms[1]) if len(transforms)==2 else np.zeros(3)
    gs,gt=affine(img,'Global registration',optional=True)
    for i,step,offset in ((0,9.362,0.),(1,18.724,4.681)):
        path=str(i)
        check(isinstance(levels[i],dict) and levels[i].get('path')==path,'Expected ordered CT levels 0 and 1')
        a=vol/path/'.zattrs'
        if a.is_file():
            dims=json.loads(a.read_text()).get('_ARRAY_DIMENSIONS')
            check(dims is None or dims==['z','y','x'],'Expected ZYX array dimensions at level '+path)
        scale,shift=affine(levels[i],'Level '+path)
        check(np.allclose(gs*scale,step,rtol=1.e-5,atol=1.e-8)
              and np.allclose(gs*shift+gt,offset,rtol=1.e-5,atol=1.e-8),
              f'Level {i} requires {step} um voxel spacing and {offset} um centre offset on each axis')
def surface_cells(v,s):
    quad=v[:-1,:-1]&v[:-1,1:]&v[1:,:-1]&v[1:,1:]
    covered=np.zeros_like(v)
    for i in [0,1]:
        for j in [0,1]:
            covered[i:i+quad.shape[0],j:j+quad.shape[1]]|=quad
    check(covered[s].all(),'Every target must belong to a complete grid quadrilateral')
def setup(data):
    sheet=data/'draft.tifxyz';vol=data/'volume.zarr'
    src=StrictLocal(vol)
    registration(vol)
    _,pitch=preflight(vol,sheet,src._zarray(0),0,64)
    preflight(vol,sheet,src._zarray(1),0,42)
    check(pitch is not None and abs(pitch-9.362)<1.e-4,'This runner requires 9.362 um pitch at level 0')
    check(tuple(src.shape(1))==tuple((j+1)//2 for j in src.shape(0)),'Expected half-resolution level 1')
    P,V,meta=tifxyz.read(sheet)
    check(P.shape[:2]==V.shape and 2<=min(V.shape) and max(V.shape)<=256,'Small patches only. Expected 2 to 256 rows and columns.')
    check(np.isfinite(P).all(),'Invalid positions must use the -1 sentinel')
    check(np.all(P[~V]==-1),'Invalid positions must be (-1,-1,-1)')
    check((P[V]>0).all() and np.all(P[V]<np.array(src.shape(0))[::-1]),'Draft outside the volume')
    K=mask(data/'known.png',V.shape);S=mask(data/'solve.png',V.shape)
    check(K.any() and S.any() and not (K&S).any() and np.array_equal(K|S,V),'Masks must partition the valid draft')
    check(np.array_equal(P[K],P[K].astype('f')),'Known anchors must be exactly representable in float32 tifxyz')
    check((distance_transform_edt(~K)[S]<=co.REACH).all(),'More than 40 grid steps from an anchor')
    surface_cells(V,S)
    _, normals_ok = grid_normals(torch.from_numpy(P), torch.from_numpy(V))
    check(normals_ok.numpy()[S].all(), 'A target has no well-defined surface normal')
    spacing=np.array(grid_steps(P,V,K))*9.362
    check((np.abs(47.46/spacing-1)<=co.GRID_TOL).all(),'Draft must already have the SurfNet grid spacing')
    return src,P,V,K,S,meta,spacing
def run(args):
    check_upstream()
    data = args.data.resolve()
    weights = args.weights
    check(sha(weights) == BASE_HASH, 'This version requires the pinned SurfNet base checkpoint')
    if args.out is not None:
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(args.out)
        check(not args.out.resolve().is_relative_to(data), 'Choose an output path outside the input directory')
    src,p,v,k,s,meta,spacing=setup(data)
    print('Anchors',k.sum(),'target',s.sum(),'step (um)',spacing,flush=True)
    if args.check_only:
        print('Verified source, metadata, geometry, masks and checkpoint checksum. '
              'Required CT chunks are checked during inference.')
        return
    check(args.out is not None,'Specify --out NEW_DIRECTORY')
    check(1<=args.threads<=16,'Expected 1 to 16 threads')
    torch.set_num_threads(args.threads)
    ckpt=torch.load(weights,map_location='cpu',weights_only=True)
    spec=NetSpec.from_dict(ckpt['spec']);model=TwoStream(spec).eval()
    model.load_state_dict(ckpt['ema']);del ckpt
    torch.nn.utils.convert_conv3d_weight_memory_format(model,torch.channels_last_3d)
    settings=co.Settings(**co.FAST,ahead=0.)
    driver=co.Inference
    if args.mode in ('compact', 'sparse'):
        from compact26 import CompactInference
        driver=CompactInference
    sparse_bytes = None
    with torch.inference_mode(), ExitStack() as stack:
        if args.mode == 'sparse':
            from sparse_bp import select, use_sparse
            op = stack.enter_context(use_sparse(select()))
        if args.mode != 'reference':
            stack.enter_context(accelerated())
        vol = Vol(src)
        inf=driver(model,spec,vol,None,'cpu',tta=1,amp='fp32')
        t=time.perf_counter()
        ans=co.apply(inf,spec,None,v,p,k,s,settings,resolve=True,keep=True,log=lambda x:print(x,flush=True))
        elapsed=time.perf_counter()-t
        if args.mode == 'sparse':
            sparse_bytes = op.last_bytes()
            check(sparse_bytes > 0, 'No sparse message pass was recorded')
    q=ans['P_out']
    check({addr[0] for addr in src.seen}=={0,1},'Both input levels must have been sampled')
    check(all(np.isfinite(ans[tag][s]).all() for tag in ('move','spread')),'Nonfinite solver map')
    check(np.isfinite(q[v]).all() and np.array_equal(q[k],p[k]),'Invalid output or changed anchors')
    check((q[v]>0).all() and (q[v]<np.array(src.shape(0))[::-1]).all(),'Output outside nonzero registered range')
    used=[[*a,h] for a,h in sorted(src.seen.items())]
    inputs={t:digest(a) for t,a in zip(['P','V','K','S'],[p,v,k,s])}
    inputs.update(model=BASE_HASH,ct=hashlib.sha256(json.dumps(used).encode()).hexdigest())
    hashes={t:digest(ans[t]) for t in ('P_out','move','spread')}
    info=dict(mode=args.mode,cpu_threads=args.threads,torch=str(torch.__version__),numpy=np.__version__,seconds=elapsed,blocks=used,
              input_hashes=inputs,output_hashes=hashes,last_sparse_bytes=sparse_bytes,checked_anchors=int(k.sum()),solve=int(s.sum()),
              targeted=ans['targeted'],kept=ans['kept'],packed=getattr(inf,'packed',None),fallback=getattr(inf,'fallback',None),times=ans['times'])
    out=args.out;out.parent.mkdir(exist_ok=True,parents=True)
    tmp=Path(tempfile.mkdtemp(dir=out.parent,prefix='.cpu-correct-'))
    try:
        tifxyz.write(tmp/'surface.tifxyz',q,v,{**{a:b for a,b in meta.items() if a not in ('bbox','method','surfnet')},'method':'SurfNet CPU correction','input_method':meta.get('method')})
        qt,vt,_=tifxyz.read(tmp/'surface.tifxyz')
        check(np.array_equal(vt,v) and np.array_equal(qt[v],q[v].astype('f')),'tifxyz roundtrip mismatch')
        check(np.array_equal(qt[k],p[k]),'Saved tifxyz changed an anchor')
        check((qt[v]<np.array(src.shape(0))[::-1]).all(),'Saved tifxyz outside the volume')
        np.savez_compressed(tmp/'maps.npz',known=k,solve=s,move=ans['move'],spread=ans['spread'],raw_xyz=q)
        (tmp/'report.json').write_text(json.dumps(info,indent=2))
        if out.exists() or out.is_symlink():raise FileExistsError(out)
        tmp.rename(out)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('Wrote', out, 'after', round(elapsed, 2), 's')


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True, help='Registered case directory')
    p.add_argument('--weights', type=Path, required=True, help='Local SurfNet base checkpoint')
    p.add_argument('--out', type=Path, help='New directory outside the input tree')
    p.add_argument('--check-only', action='store_true',
                   help='Check source and input metadata, masks, geometry and checkpoint digest')
    p.add_argument('--threads', type=int, default=5)
    p.add_argument('--mode', choices=['fast', 'reference', 'compact', 'sparse'], default='fast')
    a = p.parse_args()
    if not __debug__:
        p.error('Run with Python assertions enabled')
    if not a.check_only and a.out is None:
        p.error('--out is required for inference')
    run(a)


if __name__ == '__main__':
    cli()
