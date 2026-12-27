# Python 3.12 | sheet_repair.py | Forge3D | UV and geometry repair before GLB export
from collections import Counter
import numpy as np
from PIL import Image
from scipy import ndimage as nd

# Side material for each semantic volume. Values are in sRGB, as is the sheet.
BASE={'Face':(241,192,166),'Hand_L':(232,178,149),'Hand_R':(232,178,149),
      'Neck':(210,152,125),'Forearms':(237,183,154),'Sleeves':(36,35,40),
      'Kimono':(32,31,36),'Haori':(35,34,39),'Hakama':(36,35,40),
      'Obi':(208,197,178),'Tabi':(224,217,206)}
SKIN={'Face','Hand_L','Hand_R','Forearms','Neck'}

class Repair:
    def __init__(self,tex):
        self.s=tex.width/3200
        self.atlas=tex
        self.source=np.array(tex)
        self.counts=Counter()
        self.slot=0

    def side(self,figure,strip,material,reverse):
        # Columns run from the silhouette toward the interior of each half-ring.
        # Map to true arc length instead of projecting almost parallel to the camera.
        name=figure.name
        s=self.s
        rows,n=strip.shape[:2]
        p=strip.reshape(-1,3)
        uv=np.column_stack(material(p[:,0],p[:,1])).reshape(rows,n,2)
        dxyz=np.linalg.norm(np.diff(strip,axis=1),axis=2)
        duv=np.linalg.norm(np.diff(uv,axis=1),axis=2)
        collapsed=duv<dxyz*.42
        self.counts['compressed_uv_edges']+=int(collapsed.sum())
        # Separate island with a 3px gutter on each side, far from texture charts.
        x0=12+self.slot*38
        if x0+38>2600:raise ValueError('Área de texturas laterais esgotada.')
        self.slot+=1
        self.counts['side_charts']+=1
        arc=np.cumsum(np.column_stack((np.zeros(rows),dxyz)),axis=1)
        arc/=np.maximum(arc[:,-1:],.0001)
        axial=np.r_[0,np.cumsum(np.linalg.norm(np.diff(strip[:,0],axis=0),axis=1))]
        axial/=max(axial[-1],.0001)
        x=round(x0*s);y=round(2805*s)
        w=round(28*s);h=min(round(357*s),max(24,round(np.ptp(p[:,1])*s)))
        col=np.linspace(0,1,w)[None,:,None]
        row=np.linspace(0,1,h)
        idx=np.interp(row,axial,np.arange(rows))
        # Sample the transition strip in source texture space. Preserve details at
        # the front-facing edge and suppress streaks on grazing surfaces.
        coords=np.array([np.interp(col.ravel(),a,np.arange(n)) for a in arc])
        coords=np.stack([np.broadcast_to(idx[:,None],(h,w)),
                         nd.map_coordinates(coords,[idx[:,None]+np.zeros((1,w)),
                                             np.zeros((h,1))+np.arange(w)],order=1,mode='nearest')])
        u,v=[nd.map_coordinates(uv[:,:,k],coords,order=1,mode='nearest')*s-.5 for k in (0,1)]
        rgb=np.stack([nd.map_coordinates(self.source[:,:,k],[v,u],order=1,mode='nearest')
                      for k in range(3)],axis=2).astype('f')
        base=np.array(BASE[name],dtype='f')
        if name in SKIN:
            fade=(.88 if name=='Face' else .76)
            under=base*(.87+.13*col)
            # Ink, cloth and hair leaking onto a cheek or finger are common
            # at tight boundaries. Retain the portrait's central eyes and lips.
            bad=(rgb[:,:,0]<101)|(rgb[:,:,0]<rgb[:,:,2]+8)
            if name=='Face':
                rgb[bad]=base
                # A clipped portrait at the jaw can smear a single ink column
                # across the entire side. Blend its low frequencies into the cheek.
                softened=nd.gaussian_filter(rgb,(2.7,1.8,0))
                blend=np.clip((col-.90)*10,0,1)
                rgb=softened*(1-blend)+rgb*blend
                under=base*(.92+.08*col)
                self.counts['cheek_texels_repaired']+=int(bad.sum())
        else:
            fade=.70
            under=base*(.92+.08*np.cos(5.6*col+row[:,None,None]*2))
        weight=np.clip((col-fade+.36)/(1-fade+.36),0,1)
        weight=weight*weight*(3-2*weight)
        pixels=np.clip(rgb*weight+under*(1-weight),0,255).astype('uint8')
        self.atlas.paste(Image.fromarray(np.pad(pixels,((3,3),(3,3),(0,0)),mode='edge')),(x,y))
        u=(x+3.5+arc*(w-1))/s
        v=(y+3.5+axial[:,None]*(h-1))/s
        figure.surface(strip,lambda px,py:(u,v),reverse)

    def root(self,points,anchor,tolerance=2.):
        # Lock a trailing ribbon to its knot in all three axes, then decay
        # the correction along the free end so the hanging contour survives.
        p=np.array(points,float)
        delta=anchor-p[0]
        error=np.linalg.norm(delta)
        self.counts['anchors_checked']+=1
        if error>tolerance:
            p+=np.exp(-np.arange(len(p))[:,None]*1.8)*delta
            self.counts['anchors_repaired']+=1
        if np.linalg.norm(p[0]-anchor)>tolerance:raise ValueError('Ponta da faixa solta.')
        return p

    def clean(self,points,faces,uv):
        if not (np.isfinite(points).all() and np.isfinite(uv).all()):
            raise ValueError('Coordenadas não finitas na malha.')
        if uv.min()<-.005 or uv.max()>1.005:raise ValueError('Textura fora do atlas.')
        self.counts['clamped_uv']+=int(np.count_nonzero((uv<0)|(uv>1)))
        np.clip(uv,0,1,out=uv)
        a,b,c=points[faces].transpose(1,0,2)
        area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
        valid=area>1e-12
        self.counts['degenerate_triangles_removed']+=int((~valid).sum())
        return faces[valid]

def inspect_export(glb,parts):
    from io import BytesIO
    doc=glb.doc
    triangles=[]
    vertices=0
    view=doc['bufferViews'][doc['images'][0]['bufferView']]
    start=view.get('byteOffset',0)
    with Image.open(BytesIO(glb.bin[start:start+view['byteLength']])) as image:
        size=image.size
        image.verify()
    for mesh in doc['meshes']:
        for prim in mesh['primitives']:
            attr=prim['attributes']
            pts=glb.read(attr['POSITION'])
            vertices+=len(pts)
            faces=glb.read(prim['indices']).reshape(-1,3)
            if not len(faces) or not {'TEXCOORD_0','WEIGHTS_0','JOINTS_0'}<=attr.keys():
                raise ValueError('O GLB perdeu a malha, os pesos ou a textura.')
            triangles.append(pts[faces])
    xyz=np.concatenate(triangles)
    dims=np.ptp(xyz.reshape(-1,3),axis=0)
    if len(parts)!=len(triangles) or dims[1]<1.45 or dims[2]<.25:
        raise ValueError('Arquivo 3D incompleto ou sem volume.')
    return dict(silhouettes=silhouette_checks(xyz),texture_size=size,vertices=vertices,
                faces=len(xyz),dimensions_m=np.round(dims.astype(float),4).tolist())

def silhouette_checks(xyz):
    """Rasterize the exported rest silhouette. Opposite views share a mask."""
    from PIL import ImageDraw
    checks={}
    for angle in (0,45,90,135):
        a=np.deg2rad(angle)
        xy=np.stack((xyz[:,:,0]*np.cos(a)-xyz[:,:,2]*np.sin(a),xyz[:,:,1]),axis=-1)
        xy-=xy.min(axis=(0,1))
        xy*=376/max(xy.max(),1e-6)
        canvas=Image.new('L',(384,384))
        draw=ImageDraw.Draw(canvas)
        # Subpixel faces can be covered by their vertices alone.
        pix=xy.astype(np.int32)+3
        for t in pix[(np.ptp(pix,axis=1)>1).any(1)]:
            draw.polygon(t.ravel().tolist(),fill=1)
        mask=np.array(canvas)
        mask[pix[:,:,1],pix[:,:,0]]=1
        groups,count=nd.label(mask,structure=np.ones((3,3)))
        sizes=sorted(np.bincount(groups.ravel())[1:].tolist(),reverse=True)
        if not sizes or sizes[0]<1200:raise ValueError('Silhueta incompleta.')
        loose=[n for n in sizes[1:] if n>=6]
        checks[str(angle)]=dict(detached_pixels=sum(loose),components=1+len(loose),
                                coverage=sum(sizes),review=bool(loose))
    return checks

