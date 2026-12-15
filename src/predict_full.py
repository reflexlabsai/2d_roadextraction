import argparse
from pathlib import Path
import tempfile
import shutil
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import shapes
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.geometry.polygon import orient
import fiona
from tqdm import tqdm


def positions(n, tile, stride):
    return list(range(0, max(n-tile, 0)+1, stride)) + ([max(n-tile, 0)] if max(n-tile, 0) % stride else [])


def polygons(g):
    if g.geom_type == 'Polygon':
        yield g
    elif hasattr(g, 'geoms'):
        for part in g.geoms:
            yield from polygons(part)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--model', default='models/ottawa-segformer-b2')
    p.add_argument('--output', default='outputs/full_road', type=Path)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--tile', type=int, default=512)
    p.add_argument('--stride', type=int, default=384)
    p.add_argument('--min-area', type=float, default=2.0, help='Minimum polygon area in square metres')
    p.add_argument('--simplify', type=float, default=0.15, help='Simplification tolerance in metres')
    a = p.parse_args()
    if not (0 < a.stride <= a.tile and a.tile == 512 and 0 < a.threshold < 1 and a.min_area >= 0 and a.simplify >= 0):
        p.error('Use tile 512, stride 1–512, threshold between 0 and 1, and nonnegative geometry settings')
    a.output.mkdir(parents=True, exist_ok=True)
    prob_path = a.output/'road_probability.tif'
    mask_path = a.output/'road_mask.tif'
    gpkg = a.output/'roads.gpkg'
    if any(x.exists() for x in (prob_path, mask_path, gpkg)):
        raise SystemExit('Output exists. Choose a fresh --output folder to avoid overwriting results.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    processor = SegformerImageProcessor.from_pretrained(a.model, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(a.model, local_files_only=True).to(device).eval()
    if model.config.num_labels != 2 or 'road' not in model.config.label2id:
        raise ValueError('Expected trained two-class Ottawa checkpoint with road class')
    road = model.config.label2id['road']
    with rasterio.open(a.input) as src:
        if src.crs is None or not src.crs.is_projected:
            raise ValueError('Input requires a projected CRS. Reproject to an appropriate local metric CRS first.')
        unit, factor = src.crs.linear_units_factor
        if abs(factor-1) > 1e-8:
            raise ValueError('Input projected CRS must use metres.')
        if src.count < 3 or any(d != 'uint8' for d in src.dtypes[:3]):
            raise ValueError('Expected 8-bit RGB imagery in bands 1, 2, 3.')
        h,w = src.height,src.width
        print(f'Full raster: {w} x {h}; CRS {src.crs}', flush=True)
        if shutil.disk_usage(a.output).free < h*w*12:
            raise RuntimeError('Insufficient free disk space for temporary probability accumulation and outputs.')
        tile = a.tile
        taper = np.maximum(np.hanning(tile).astype('float32'), .05)
        weights = taper[:,None]*taper[None,:]
        rows,cols = positions(h,tile,a.stride),positions(w,tile,a.stride)
        profile = dict(driver='GTiff',width=w,height=h,count=1,crs=src.crs,transform=src.transform,tiled=True,blockxsize=256,blockysize=256,compress='lzw',BIGTIFF='IF_SAFER')
        with tempfile.TemporaryDirectory(dir=a.output) as tmp:
            sums = np.memmap(Path(tmp)/'sum.bin',dtype='float32',mode='w+',shape=(h,w))
            norm = np.memmap(Path(tmp)/'norm.bin',dtype='float32',mode='w+',shape=(h,w))
            with torch.inference_mode(), tqdm(total=len(rows)*len(cols),desc='Full-image inference') as bar:
                for y in rows:
                    for x in cols:
                        hh,ww=min(tile,h-y),min(tile,w-x)
                        win=Window(x,y,ww,hh)
                        rgb=src.read([1,2,3],window=win).transpose(1,2,0)
                        valid=src.read_masks([1,2,3],window=win).min(axis=0)>0
                        if valid.any():
                            padded=np.pad(rgb,((0,tile-hh),(0,tile-ww),(0,0)),mode='edge')
                            inp=processor(images=padded,return_tensors='pt').to(device)
                            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                                logits=model(**inp).logits
                            prob=F.interpolate(logits.float(),size=(tile,tile),mode='bilinear',align_corners=False).softmax(1)[0,road].cpu().numpy()[:hh,:ww]
                            weight=weights[:hh,:ww]*valid
                            sums[y:y+hh,x:x+ww]+=prob*weight
                            norm[y:y+hh,x:x+ww]+=weight
                        bar.update(1)
            with rasterio.open(prob_path,'w',**profile,dtype='float32',nodata=-9999) as pdst, rasterio.open(mask_path,'w',**profile,dtype='uint8',nodata=255) as mdst:
                for _,win in mdst.block_windows(1):
                    y,x,hh,ww=map(int,(win.row_off,win.col_off,win.height,win.width))
                    s=sums[y:y+hh,x:x+ww]; n=norm[y:y+hh,x:x+ww]
                    valid=n>0
                    prob=np.full(s.shape,-9999,dtype='float32')
                    np.divide(s,n,out=prob,where=valid)
                    mask=np.full(s.shape,255,dtype='uint8')
                    mask[valid]=(prob[valid]>=a.threshold).astype('uint8')
                    pdst.write(prob,1,window=win); mdst.write(mask,1,window=win)
                del s,n
            del sums,norm
        crs_wkt=src.crs.to_wkt()
    # A separate foreground mask lets GDAL skip background during polygonization.
    with tempfile.TemporaryDirectory(dir=a.output) as tmp:
        fg=Path(tmp)/'foreground.tif'
        with rasterio.open(mask_path) as src, rasterio.open(fg,'w',**profile,dtype='uint8',nodata=0) as dst:
            for _,win in src.block_windows(1):
                dst.write((src.read(1,window=win)==1).astype('uint8'),1,window=win)
        surface_schema={'geometry':'Polygon','properties':{'road_id':'int','area_m2':'float'}}
        edge_schema={'geometry':'MultiLineString','properties':{'road_id':'int','length_m':'float'}}
        count=0
        from shapely.geometry import MultiLineString
        from shapely.validation import make_valid
        with rasterio.open(fg) as src, fiona.open(gpkg,'w',driver='GPKG',layer='road_surfaces',schema=surface_schema,crs_wkt=crs_wkt) as dst:
            batch=[]
            for geom,value in shapes(rasterio.band(src,1),mask=rasterio.band(src,1),transform=src.transform,connectivity=4):
                if value!=1: continue
                g=shape(geom)
                if not g.is_valid: g=make_valid(g)
                for poly in polygons(g):
                    if poly.area<a.min_area: continue
                    poly=poly.simplify(a.simplify,preserve_topology=True)
                    if poly.is_empty or poly.area<a.min_area: continue
                    count+=1
                    batch.append({'geometry':mapping(poly),'properties':{'road_id':count,'area_m2':poly.area}})
                    if len(batch)>=500: dst.writerecords(batch); batch.clear()
            if batch: dst.writerecords(batch)
        with fiona.open(gpkg,layer='road_surfaces') as src, fiona.open(gpkg,'w',driver='GPKG',layer='road_edges',schema=edge_schema,crs_wkt=crs_wkt) as dst:
            batch=[]
            for feat in src:
                poly=shape(feat['geometry'])
                lines=[poly.exterior,*poly.interiors]
                edge=MultiLineString(lines)
                batch.append({'geometry':mapping(edge),'properties':{'road_id':feat['properties']['road_id'],'length_m':edge.length}})
                if len(batch)>=500: dst.writerecords(batch); batch.clear()
            if batch: dst.writerecords(batch)
    print(f'Road polygons: {count}; output: {gpkg.resolve()}')
    if count==0: print('WARNING: No road polygons survived the threshold and minimum-area settings.')

if __name__=='__main__': main()
