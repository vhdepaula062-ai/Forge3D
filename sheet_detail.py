# Python 3.12 | sheet_detail.py | Forge3D texture reconstruction on CPU
"""Tiled NumPy adaptation of bloc97's MIT Anime4K x2 M (see vendor/Anime4K).
Keep its trained matrices in the original shader, never execute shader text.
"""
from functools import lru_cache
from pathlib import Path
import re
import hashlib
import numpy as np
from PIL import Image

@lru_cache(maxsize=1)
def coefficients():
    file=Path(__file__).parent/'vendor/Anime4K/Anime4K_Upscale_CNN_x2_M.glsl'
    raw=file.read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(raw).hexdigest()!='716e02098a68f0d648761f2b96b4dd139e1cb09b174bb369fca3aa34328fff7e':
        raise ValueError('Pesos Anime4K diferentes da versão verificada.')
    conv=[]
    for block in raw.decode().split('//!DESC')[1:-1]:
        def floats(s):return np.fromstring(s,sep=',',dtype=np.float32)
        bias=floats(re.search(r'result \+= vec4\((.*?)\);',block)[1])
        weights=[(int(k),int(float(x or 0)),int(float(y or 0)),floats(w).reshape(4,4))
                 for w,k,x,y in re.findall(r'mat4\((.*?)\) \* (?:go|g)_(\d+)(?:\(([-.\d]+), ([-.\d]+)\))?;',block)]
        conv.append((bias,weights))
    if [len(w) for _,w in conv]!=[9]+[18]*6+[14]:
        raise ValueError('Arquitetura de super-resolução incompatível.')
    return conv

def residual(rgb):
    h,w=rgb.shape[:2]
    layers=coefficients()
    result=np.broadcast_to(layers[-1][0],(h,w,4)).copy()
    # Each hidden layer is split into its positive and negative features.
    # Accumulate the final skip projection immediately to bound peak memory.
    sources=[np.pad(rgb,((1,1),(1,1),(0,0)),mode='edge')]
    for i,(bias,weights) in enumerate(layers[:-1]):
        hidden=np.broadcast_to(bias,result.shape).copy()
        for k,dx,dy,matrix in weights:
            src=sources[k][1+dy:h+1+dy,1+dx:w+1+dx]
            hidden+=src@matrix[:src.shape[2]]
        split=[np.maximum(hidden,0),np.maximum(-hidden,0)]
        for k,_,_,matrix in layers[-1][1]:
            if k//2==i:result+=split[k%2]@matrix
        sources=[np.pad(a,((1,1),(1,1),(0,0)),mode='edge') for a in split]
    return result.reshape(h,w,2,2).transpose(0,2,1,3).reshape(h*2,w*2)

def upscale(rgb,tile=144):
    h,w=rgb.shape[:2]
    base=np.asarray(Image.fromarray(rgb).resize((2*w,2*h),Image.Resampling.BILINEAR),np.float32)
    for y in range(0,h,tile):
        for x in range(0,w,tile):
            top=max(y-8,0);left=max(x-8,0)
            local=rgb[top:y+tile+8,left:x+tile+8].astype('f')/255
            delta=residual(local)[2*(y-top):2*(y-top+tile),2*(x-left):2*(x-left+tile)]
            # Bound ringing on high-contrast lashes and outlines.
            base[2*y:2*y+tile*2,2*x:2*x+tile*2]+=np.clip(delta*255,-52,52)[:,:,None]
    return np.clip(base+.5,0,255).astype('uint8')

class Details:
    def __init__(self,atlas):
        self.atlas=atlas
        self.maps=[]
        self.records=[]
        # UV islands occupy the unused right-hand strip of the export atlas.
        for label,box,dest in [
            ('portrait',(1648,557,1860,877),(2630,160)),
            ('fringe',(536,197,812,427),(2620,832)),
            ('grip',(174,1170,332,1526),(2620,1316)),
            ('fist',(696,1610,825,1930),(2620,2056)),
            ('combat',(2040,1270,2240,1507),(2620,2720)),
            ('ear',(874,202,1030,444),(1200,180))]:
            self.add(label,box,dest)

    def add(self,label,box,dest):
        s=self.atlas.width/3200
        x,y,r,b=map(round,np.array(box)*s)
        dx,dy=map(round,np.array(dest)*s)
        old=np.asarray(self.atlas.crop((x,y,r,b)))
        enhanced=Image.fromarray(upscale(old))
        if dx+enhanced.width>self.atlas.width or dy+enhanced.height>self.atlas.height:
            raise ValueError('Textura fora da área reservada.')
        reduced=np.asarray(enhanced.resize((r-x,b-y),Image.Resampling.BOX))
        err=float(np.abs(reduced.astype('f')-old).mean())
        if err>7: # keep the original lines if neural enhancement changes too much
            enhanced=Image.fromarray(old).resize(enhanced.size,Image.Resampling.LANCZOS)
        self.atlas.paste(enhanced,(dx,dy))
        self.maps.append((np.array([x,y]),np.array([r,b]),np.array([dx,dy])))
        self.records.append(dict(area=label,scale=2,mapped_patches=0,method='Lanczos' if err>7 else 'Anime4K CNN M',
                                 roundtrip_mae=round(err,3),size=list(enhanced.size)))

    def remap(self,uv):
        xy=np.column_stack((uv[:,0],1-uv[:,1]))*self.atlas.width
        lo,hi=xy.min(0),xy.max(0)
        if np.max(hi-lo)<1:return uv
        # Never split a triangle across two independently packed UV islands.
        for record,(a,b,d) in zip(self.records,self.maps):
            if np.all(lo>=a+1) and np.all(hi<=b-1):
                record['mapped_patches']+=1
                dest=((xy-a)*2+d)/self.atlas.width
                dest[:,1]=1-dest[:,1]
                return dest
        return uv

