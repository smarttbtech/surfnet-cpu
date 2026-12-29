"""Validate the supported subset of local OME-Zarr and tifxyz."""
import json
import math
import numpy as np
import tifffile

WORK_LIMIT=512*1024**2

def preflight(root,mesh,meta,radius,capacity):
    """Check declared registration assumptions and memory before reading mesh pixels."""
    if meta.get('order')!='C':
        raise ValueError('Only C-order chunks are supported. Convert Fortran-order data first.')
    if not (meta.get('zarr_format')==2 and meta.get('chunks')==[128]*3 and
            len(meta.get('shape',[]))==3 and all(type(i) is int and i>=2 for i in meta['shape']) and
            meta.get('filters') in ([],None) and meta.get('dimension_separator','.') in ('.','/') and
            meta.get('fill_value')==0):
        raise ValueError('Requires Zarr v2, three ZYX dimensions, uint8 128^3 chunks, zero fill, no filters')
    if meta.get('compressor') is not None:
        try:
            import numcodecs
            numcodecs.get_codec(meta['compressor'])
        except ImportError as e:
            raise ImportError('Install numcodecs for compressed Zarr chunks') from e
    attrs=root/'.zattrs'
    pitch_um=None
    if attrs.is_file():
        data=json.loads(attrs.read_text())
        if 'multiscales' in data:
            scales=data['multiscales']
            if len(scales)!=1:raise ValueError('Expected exactly one multiscale image')
            img=scales[0]
            levels=img.get('datasets',[])
            if not levels or levels[0].get('path')!='0':
                raise ValueError('Expected multiscale level 0 in directory 0')
            axes=img.get('axes')
            units=[]
            if axes is not None:
                if [x.get('name') if isinstance(x,dict) else x for x in axes]!=['z','y','x']:
                    raise ValueError('Only ZYX spatial axes are supported')
                if any(isinstance(x,dict) and x.get('type','space')!='space' for x in axes):
                    raise ValueError('Only ZYX spatial axes are supported')
                units=[x.get('unit') if isinstance(x,dict) else None for x in axes]
                if len(set(units))!=1:raise ValueError('Inconsistent spatial units')
            scale=1.
            for transform in img.get('coordinateTransformations',[])+levels[0].get('coordinateTransformations',[]):
                kind=transform.get('type')
                if kind=='translation' and transform.get('translation')==[0,0,0]:continue
                if kind!='scale':raise ValueError('Only isotropic scaling and zero translation are supported')
                factors=np.asarray(transform.get('scale'),dtype=float)
                if (factors.shape!=(3,) or not np.isfinite(factors).all() or
                        np.any(factors<=0.) or not np.allclose(factors,factors[0],rtol=1.e-8,atol=0.)):
                    raise ValueError('Expected isotropic level-0 voxels')
                scale*=float(factors[0])
            if units and units[0] in ('micrometer','um','µm') and any(
                    a.get('type')=='scale' for d in (img,levels[0]) for a in d.get('coordinateTransformations',[])):
                pitch_um=scale
    array_attrs=root/'0'/'.zattrs'
    if array_attrs.is_file():
        dims=json.loads(array_attrs.read_text()).get('_ARRAY_DIMENSIONS')
        if dims is not None and dims!=['z','y','x']:raise ValueError('Expected ZYX array dimensions')
    m=json.loads((mesh/'meta.json').read_text()) if (mesh/'meta.json').is_file() else {}
    if m.get('format','tifxyz')!='tifxyz':raise ValueError('Expected tifxyz metadata')
    if m.get('units','voxel') not in ('voxel','voxels','level-0 voxel','level-0 voxels'):
        raise ValueError('Mesh positions must be XYZ level-0 voxel coordinates')
    if pitch_um is not None and 'pitch_um' in m and not math.isclose(float(m['pitch_um']),pitch_um,rel_tol=1.e-5):
        raise ValueError('Mesh pitch_um disagrees with OME level-0 voxel size')
    sizes=[]
    for axis in 'xyz':
        with tifffile.TiffFile(mesh/(axis+'.tif')) as tif:
            series=tif.series[0]
            if series.dtype.kind!='f' or len(series.shape)!=2 or min(series.shape)<2:
                raise ValueError('Need 2D floating-point tifxyz coordinate images')
            sizes.append(series.shape)
    if len(set(sizes))!=1:raise ValueError('The x/y/z TIFF grids must have identical dimensions')
    pixels=math.prod(sizes[0])
    # Include the cache, decoded host chunks, stacking, grid and output arrays.
    # This is an allocation guard, not a bound on process RSS or external codecs.
    grid=math.prod((q+127)//128 for q in meta['shape'])
    need=64*1024**2+3*capacity*128**3+16*grid+pixels*(192+8*(2*radius+1))
    if need>WORK_LIMIT:
        raise MemoryError(f'Estimated array workspace {math.ceil(need/1024**2)} MiB exceeds '
                          f'{WORK_LIMIT//1024**2} MiB. Reduce the size of the registered volume and draft.')
    return need,pitch_um
