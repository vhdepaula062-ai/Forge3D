# Python 3.12 | sheet_model.py | Forge3D | local multi-view character reconstruction
"""Fit a garment and anatomy prior to registered views. Coordinates are in the
design sheet's canonical frame, with Y down and Z towards the front camera.
The prior describes a swordsman in a torn robe. Other layouts use the generic
single-subject path instead of inheriting the swordsman's appearance.
"""
import json
import math
import sys
import gc
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from sheet_detail import Details
from sheet_repair import Repair, BASE

# Hair centroids from the profile's neutral, rear, portrait, action and side landmarks.
LANDMARKS = np.array([[532,988],[1310,1026],[1750,616],[1902,1118],
                      [2196,648],[2144,1318],[2428,1050],[2776,1014]],float)
PALETTE = dict(ink='#171419', cloth='#222126',fold='#16151a',lit='#343238',
               edge='#47434a',skin='#eebda2',tan='#bc8468',pale='#ffe0c5',
               white='#ede6d8',linen='#c4b8a2',brown='#80644a',gold='#b49468',
               metal='#c0c0c4',steel='#4d4d58',hair='#ed9139',light='#ffa947',
               amber='#d2712a',shade='#ad4d19',sole='#bc9e79')

def regions(mask, minimum):
    labels,_ = nd.label(mask, np.ones((3,3)))
    counts = np.bincount(labels.ravel())
    return [(s[1].start,s[0].start,s[1].stop,s[0].stop, int(counts[i]),i)
            for i,s in enumerate(nd.find_objects(labels),1) if counts[i] >= minimum],labels

def analyse(src):
    size=800
    im=ImageOps.pad(src,(size,size),color='white')
    a=np.asarray(im).astype(np.int16)
    r,g,b=a.transpose(2,0,1)
    hair=nd.binary_closing((r>168)&(r*100>g*122)&(g*100>b*132)&(g>67))
    regions_h,_=regions(hair,170)
    blobs,labels=regions(a.min(axis=2)<199,500)
    # Ignore decorative text, heads and accessory close-ups for full-height detection.
    tall=[box for box in blobs if box[3]-box[1] > 285]
    if len(tall)<2:
        return None,None
    ink=np.argwhere(a.min(axis=2)<175)
    y,x=ink.min(0); y1,x1=ink.max(0)+1
    scale=np.array([(x1-x)/3076,(y1-y)/2260])
    off=np.array([x,y])-scale*[56,488]
    centers=np.array([[(x0+x2)/2,(y0+y2)/2] for x0,y0,x2,y2,_,_ in regions_h])
    if len(centers)>=7 and len(tall)>=3:
        err=np.linalg.norm((centers[None,:,:]-off)/scale-LANDMARKS[:,None,:],axis=2)
        near=err.argmin(1)
        good=err.min(1)<42
        if good.sum()>=7 and len(set(near[good]))>=7:
            # Registration compensates for resizing, blank margins and cropped pages.
            factor=max(src.size)/size
            offset=(np.array(src.size)-max(src.size))/2
            rect=np.r_[off*factor+offset,(off+scale*3200)*factor+offset]
            return dict(box=rect.tolist(), landmarks=int(good.sum()),
                        error_px=round(float(err.min(1)[good].mean()),2)),None
    # Unregistered sheets: isolate the dominant tall connected silhouette for TripoSR.
    # Preserve enclosed whites and discard other figures even when boxes overlap.
    if len(tall)>=2 and np.mean(a.min(2)>235)>.40:
        box=max(tall,key=lambda q:q[4])
        mask=nd.binary_fill_holes(labels==box[5])
        mask=nd.binary_dilation(mask,iterations=1)
        m=Image.fromarray(mask).convert("L").resize((max(src.size),)*2)
        dx,dy=((max(src.size)-k)//2 for k in src.size)
        m=m.crop((dx,dy,dx+src.width,dy+src.height))
        return None,Image.composite(src,Image.new('RGB',src.size,'white'),m).crop(m.getbbox())
    return None,None

def load_rgb(path):
    with Image.open(path) as original:
        if original.width*original.height>26000000:
            raise ValueError("Limite de 26 megapixels por imagem.")
        im=ImageOps.exif_transpose(original)
        if 'A' in im.getbands() or 'transparency' in im.info:
            rgba=im.convert('RGBA')
            mat=Image.new('RGB',im.size,'white')
            mat.paste(rgba,mask=rgba.getchannel('A'))
            return mat
        return im.convert('RGB')

def canonical(src,registration):
    rect=registration["box"]
    target=4096 if rect[2]-rect[0]>2100 else 2048
    return src.transform((target,)*2,Image.Transform.EXTENT,rect,
                         resample=Image.Resampling.BICUBIC,fillcolor='white')

def front(x,y): return x,y
def rear(x,y): return 1280-(x-530)*.96, y-16
def color_uv(name):
    return 60+list(PALETTE).index(name)*128,70

class Figure:
    def __init__(self,sheet):
        self.parts={}
        self.name="body"
        # Bake a texture gutter around silhouettes so bilinear sampling and
        # oblique views cannot expose the sheet's white paper on the mesh.
        canvas=np.array(sheet)
        s=sheet.width/3200
        for x1,y1,x2,y2 in [(0,724,967,2747),(967,900,1595,2747),(1595,480,1940,1007),(1550,1070,2600,2760)]:
            region=canvas[int(y1*s):int(y2*s),int(x1*s):int(x2*s)]
            paper=region.min(axis=2)>238
            region[paper]=[31,30,35]
        # Separate clean fabric and hair patches for the areas hidden by the blade.
        self.tex=Image.fromarray(canvas)
        del region,canvas,paper
        from PIL import ImageDraw
        draw=ImageDraw.Draw(self.tex)
        s=sheet.width/3200
        for key,value in PALETTE.items():
            x,y=color_uv(key)
            draw.rectangle(((x-49)*s,(y-49)*s,(x+49)*s,(y+49)*s),value)
        self.pixels=np.asarray(sheet.resize((3200,3200),Image.Resampling.LANCZOS))
        self.ink=self.pixels.min(axis=2)<205
        cloth=self.pixels[1150:2560,960:1600].copy()
        yy,xx=np.indices(cloth.shape[:2])
        cover=(abs(xx-(452-yy*.35))<128)&(yy<1200)
        cloth[cover]=cloth[yy[cover],(xx[cover]%89)+207]
        cloth[cloth.min(axis=2)>100]=[31,30,36]
        self.tex.paste(Image.fromarray(cloth).resize((int(480*s),int(480*s))),
                       (int(10*s),int(172*s)))
        cap=self.pixels[885:1095,400:660].copy()
        r,g,b=cap.transpose(2,0,1).astype(float)
        valid=(r>143)&(r>g*1.18)&(g>b*1.31)
        cap[~valid]=cap[tuple(nd.distance_transform_edt(~valid,return_distances=False,return_indices=True)[:,~valid])]
        self.tex.paste(Image.fromarray(cap).resize((int(260*s),int(210*s))),
                       (int(545*s),int(208*s)))
        # Use the profile cheek as a continuous strip between the portrait
        # and the ear. Keep the eye in the frontal UV island only.
        cheek=self.pixels[1065:1172,2737:2797].copy()
        red,green,blue=cheek.transpose(2,0,1).astype(float)
        ok=(red>120)&(red>green*1.05)&(blue<211)&(green>blue)
        if ok.any():
            cheek[~ok]=cheek[tuple(nd.distance_transform_edt(~ok,return_distances=False,return_indices=True)[:,~ok])]
        self.tex.paste(Image.fromarray(cheek).resize((int(136*s),int(220*s))),
                       (int(882*s),int(214*s)))
        del cloth,yy,xx,cover
        self.details=Details(self.tex)
        self.repair=Repair(self.tex)

    def surface(self,p,texture,reverse=False):
        p=np.asarray(p,dtype=float)
        rows,cols=p.shape[:2]
        ij=np.arange(rows*cols).reshape(rows,cols)[:-1,:-1].reshape(-1,1)
        f=(ij+[0,cols,1,1,cols,cols+1]).reshape(-1,3)
        if reverse: f=f[:,::-1]
        if isinstance(texture,str):
            uv=np.broadcast_to(color_uv(texture),(rows,cols,2))
        else:
            uv=np.stack(np.broadcast_arrays(*texture(p[:,:,0],p[:,:,1])),axis=-1)
        u=uv.reshape(-1,2).astype(float)/3200
        u[:,1]=1-u[:,1]
        self.parts.setdefault(self.name,[]).append((p.reshape(-1,3),f,u))

    def loft(self,profile,face=front,back='cloth',folds=0,amount=0,phase=0,
             exp=1,detail=36,deform=None,fit=None):
        # Rings interpolate measured horizontal extents, depth and centreline.
        data=np.asarray(profile,float)
        y=np.unique(np.r_[data[:,0],np.linspace(data[0,0],data[-1,0],detail)])[:,None]
        left,right,depth,z0=[v[:,None] for v in PchipInterpolator(data[:,0],data[:,1:])(y.ravel()).T]
        if fit is not None:
            # Snap exposed boundaries to nearby contours only. Occluded edges retain the prior.
            for v,sign in ((left,-1),(right,1)):
                for i,h in enumerate(y.ravel()):
                    if not fit[0]<h<fit[1]:continue
                    row=self.ink[int(h)]
                    edges=np.flatnonzero(row & ~np.roll(row,-sign))
                    if len(edges):
                        e=edges[np.argmin(abs(edges-v[i,0]))]
                        if abs(e-v[i,0])<fit[2]: v[i,0]=e-sign*2
            # Reject inverted and stair-stepped silhouette measurements.
            raw=PchipInterpolator(data[:,0],data[:,1:3])(y.ravel())
            bad=(left[:,0]+4>=right[:,0])
            self.repair.counts['inverted_sections_repaired']+=int(bad.sum())
            for k,v in enumerate((left,right)):
                delta=v[:,0]-raw[:,k]
                delta[bad]=0
                v[:,0]=raw[:,k]+nd.gaussian_filter1d(delta,.92)
        for side,material in [(1,face),(-1,back)]:
            t=np.linspace(-np.pi/2,np.pi/2,65)[None,:]
            q=np.sign(np.sin(t))*abs(np.sin(t))**exp
            x=(left+right)/2+(right-left)*q/2
            z=z0+side*depth*np.maximum(0,np.cos(t))**exp
            if folds:
                theta=t*folds+phase+.35*np.sin(y/125+2*t)
                z+=side*amount*(np.cos(theta)-.32*np.cos(2*theta))*np.cos(t)
            yy=np.broadcast_to(y,x.shape).copy()
            if deform:x,yy,z=deform(x,yy,z,side,t)
            vertices=np.stack([x,yy,z],-1)
            if self.name in BASE and callable(material):
                cut={'Face':16,'Sleeves':15,'Hand_R':10,'Hand_L':10,'Hakama':13}.get(self.name,11)
                self.surface(vertices[:,cut:-cut],material,side<0)
                self.repair.side(self,vertices[:,:cut+1],material,side<0)
                self.repair.side(self,vertices[:,-cut-1:][:,::-1],material,side>0)
            else:
                self.surface(vertices,material,side<0)
            for end in (0,-1):
                center=np.broadcast_to([(left[end,0]+right[end,0])/2,y[end,0],z0[end,0]],(x.shape[1],3))
                rim=np.stack([x[end],yy[end],z[end]],-1)
                cap={'Hand_L':'skin','Hand_R':'skin','Face':'skin','Forearms':'tan','Neck':'tan',
                     'Obi':'linen','Hair':'amber','Tabi':'white'}.get(self.name,'fold')
                self.surface(np.stack([rim,center]),cap,(end==0)^(side<0))

    def tube(self,points,radii,mat,n=12,thin=1.):
        p=np.array(points,dtype=float)
        d=np.gradient(p,axis=0)
        d/=np.linalg.norm(d,axis=1)[:,None]
        axis=np.eye(3)[np.argmin(np.abs(d).max(0))]
        u=np.cross(d,axis)
        u/=np.linalg.norm(u,axis=1)[:,None]
        v=np.cross(d,u)
        t=np.linspace(0,2*np.pi,n+1)[None,:,None]
        radius=np.broadcast_to(np.asarray(radii),len(p))[:,None,None]
        rim=p[:,None]+radius*(np.cos(t)*u[:,None]+thin*np.sin(t)*v[:,None])
        self.surface(np.concatenate([np.broadcast_to(p[0],(1,n+1,3)),rim,
                                     np.broadcast_to(p[-1],(1,n+1,3))]),mat,True)

    def ribbon(self,path,widths,mat,thick=4,edge='ink'):
        p=np.asarray(path,float)
        d=np.gradient(p[:,:2],axis=0)
        norm=np.column_stack([-d[:,1],d[:,0],np.zeros(len(p))])
        norm/=np.maximum(1e-6,np.linalg.norm(norm,axis=1)[:,None])
        w=norm*np.broadcast_to(widths,len(p))[:,None]/2
        v=np.linspace(-1,1,9)[None,:,None]
        top=p[:,None,:]+v*w[:,None,:]+(1-v*v)*[0,0,thick]
        low=top-[0,0,thick*2]
        self.surface(top,mat,True)
        self.surface(low,mat)
        for k in [0,-1]:
            self.surface([top[:,k],low[:,k]],edge)
            self.surface([top[k],low[k]],edge)

    def export(self,path):
        import trimesh
        scene=trimesh.Scene()
        material=trimesh.visual.material.PBRMaterial(name='Toon',baseColorTexture=self.tex,
            baseColorFactor=[255,255,255,255],metallicFactor=0.,roughnessFactor=.94,doubleSided=True)
        for name,patches in self.parts.items():
            xyz,faces,uv=zip(*patches)
            f=np.vstack([tri+off for tri,off in zip(faces,np.cumsum([0]+[len(p) for p in xyz[:-1]]))])
            points=(np.vstack(xyz)-[530,2748,0])*[.001,-.001,.001]
            coords=np.vstack([self.details.remap(p) for p in uv])
            faces=self.repair.clean(points,f,coords)
            mesh=trimesh.Trimesh(points,faces,process=False,
                  visual=trimesh.visual.TextureVisuals(uv=coords,material=material))
            mesh.remove_unreferenced_vertices()
            mesh.merge_vertices(merge_tex=False)
            normal=mesh.vertex_normals.copy()
            missing=np.linalg.norm(normal,axis=1)<.99
            if missing.any():
                self.repair.counts['normals_repaired']+=int(missing.sum())
                # A doubled-back ribbon may have two cancelling incident normals.
                idx=np.flatnonzero(missing)
                normal[idx]=mesh.face_normals[mesh.vertex_faces[idx,0]]
                mesh.vertex_normals=normal
            if not np.allclose(np.linalg.norm(mesh.vertex_normals,axis=1),1,atol=1e-5):
                raise ValueError('Normais inválidas em '+name)
            # Baked toon value bands remain visible in unlit GLB readers.
            shade=np.clip(.87+.12*abs(normal[:,2])+.12*normal[:,1]-.04*normal[:,0],.63,1.)
            shade[normal[:,1]<-.45]*=.86
            if name in ('Face','Hair','Neck','Hand_R','Hand_L','Forearms'):
                shade=.73+.27*shade
            if name in ('Hakama','Kimono','Sleeves','Haori'):
                shade*=.76+.24*np.clip((normal[:,0]+.6)/.5,0,1)
            mesh.visual.vertex_attributes['color']=np.column_stack(
                [shade*255,shade*255,shade*255,np.full(len(shade),255)]).astype(np.uint8)
            scene.add_geometry(mesh,node_name=name,geom_name=name)
        def unlit(doc):
            doc['extensionsUsed']=['KHR_materials_unlit']
            for mat in doc['materials']:mat['extensions']={'KHR_materials_unlit':{}}
            for mesh in doc['meshes']:
                for part in mesh['primitives']:
                    for idx in part['attributes'].values():
                        doc['bufferViews'][doc['accessors'][idx]['bufferView']]['target']=34962
                    doc['bufferViews'][doc['accessors'][part['indices']]['bufferView']]['target']=34963
        path.write_bytes(trimesh.exchange.gltf.export_glb(scene,include_normals=True,tree_postprocessor=unlit))
        return dict(parts=list(scene.geometry),repairs=dict(self.repair.counts))

def head(m):
    m.name='Neck'
    m.loft([(1110,490,575,54,0),(1160,485,580,68,3),(1210,474,593,81,0),
            (1265,447,617,89,7),(1310,473,580,79,13)],front,rear)
    m.name='Face'
    def shape(x,y,z,s,t):
        if s>0:
            # Nasal bridge, orbital depressions, cheek volume, mouth and chin.
            def bump(cx,cy,w,h):return np.exp(-((x-cx)/w)**2-((y-cy)/h)**2)
            z+=18*bump(530,1107,10,14)+11*bump(530,1090,9,31)
            for i in (-1,1):
                z+=4*bump(530+i*43,1103,23,18)-5*bump(530+i*32,1079,21,12)
            z+=5*bump(530,1148,25,8)+3*bump(530,1168,15,9)
        return x,y,z
    def face_uv(x,y):
        # Register portrait eyes and jaw to the whole-body view.
        limit=np.interp(y,[1000,1075,1100,1120,1150,1175,1180],[92,93,84,75,48,17,3])
        return 1754+np.clip((x-530)*1.38,-limit,limit),728+(y-1077)*1.33
    m.loft([(963,500,560,35,10),(990,461,599,74,6),(1038,450,610,84,4),
            (1075,453,607,84,8),(1100,457,603,80,12),(1124,463,597,69,21),
            (1149,483,577,53,35),(1175,514,546,21,62),(1180,528,532,3,71)],
           face_uv,'tan',exp=.84,deform=shape,detail=90)
    for i in [-1,1]:
        x=530+i*77
        m.loft([(1062,x-4,x+4,5,9),(1075,x-12,x+12,14,12),
                (1100,x-10,x+10,12,16),(1111,x-3,x+3,4,22)],'skin','tan',detail=10)
        m.tube([(x+i*9,1076,18),(x+i*11,1083,17),(x+i*8,1098,20)],2,'tan')
    m.name='Hair'
    def back_hair(x,y):return 1300-(x-530)*.72,1000+(y-1010)*.59
    def crown_uv(x,y):return np.clip(x+145,550,799),np.clip(y-677,213,412)
    m.loft([(922,521,539,9,-4),(945,470,590,73,-7),(982,435,625,102,-8),
            (1010,427,633,105,-9),(1048,433,627,91,-20),(1088,451,609,69,-40),
            (1120,475,585,36,-59),(1143,505,555,12,-59)],
            crown_uv,back_hair,detail=40)
    # Overlapping locks with faceted ridges. The root and tip contours are
    # measured in the front drawing. Hair also wraps around the occiput.
    def lock(root,tip,w,depth,mat,flip=False):
        p=np.array(root,float); q=np.array(tip,float)
        d=q-p
        u=np.array([-d[1],d[0],0.])
        u/=max(np.linalg.norm(u),1.)
        ring=np.array([p-w*u,p+[0,0,depth],p+w*u,p-[0,0,depth],p-w*u])
        mid=ring*.54+q*.46+[0,-4,0]
        patch=np.stack([ring,mid,np.broadcast_to(q,ring.shape)])
        m.surface(patch,mat,flip)
    fringe=[(437,1040),(442,1084),(457,1058),(463,1093),(479,1061),(487,1081),
            (501,1052),(511,1073),(527,1091),(540,1052),(553,1071),(566,1050),
            (581,1079),(591,1050),(603,1084),(613,1068),(623,1077)]
    for k,(x,y) in enumerate(fringe):
        z=109-66*((x-530)/96)**2
        lock((530+(x-530)*.80,989+(k%3)*6,z-12),(x,y,z),15+(k%3)*3,14,crown_uv)
    crown=[(428,1057),(414,1023),(431,1004),(410,992),(433,978),(414,952),
           (454,953),(457,912),(501,932),(507,891),(547,922),(568,897),
           (589,933),(619,919),(609,951),(646,951),(626,980),(642,993),(628,1018),(649,1039),(621,1061)]
    for i,(x,y) in enumerate(crown):
        # Refine the outer spikes using the measured pigmentation of the image.
        patch=m.pixels[y-8:y+9,x-8:x+9].astype(float)
        ys,xs=np.where((patch[:,:,0]>150)&(patch[:,:,1]>74)&(patch[:,:,0]>1.6*patch[:,:,2]))
        if len(xs):
            j=np.argmax((xs-8)*(x-530)+(ys-8)*(y-1015))
            x+=int(xs[j])-8;y+=int(ys[j])-8
        lock((530+(x-530)*.54,1014+(y-1014)*.51,22),(x,y,14+(i%3)*11),27,39,crown_uv)
    for j in range(4):
        for k in range(13):
            a=(k-6)*.253+.095*(j%2)
            h=980+j*40
            r=[81,98,96,75][j]
            x=530+np.sin(a)*r; z=-9-np.cos(a)*r
            tip=(530+np.sin(a+.045)*r*1.18,h+[-58,-28,37,50][j]+9*math.cos(k*7),z*1.17)
            lock((x,h,z*.83),tip,21,23,['light','hair','amber','shade'][j],True)
    for sign in [-1,1]:
        for j in range(5):
            lock((530+sign*(75+j),990+j*8,47-j*17),
                 (530+sign*(92+7*math.sin(2*j)),1073+j*8,39-j*19),
                 15,17,['hair','amber','hair','amber','shade'][j])

def clothes(m,carried):
    m.name='Kimono'
    def without_sword(x,y):
        u,v=rear(x,y)
        # Map the fabric beneath the sheathed blade to adjacent clean fabric.
        return 10+(u-960)*.75,172+(v-1150)*.34
    m.loft([(1170,491,570,73,-8),(1190,448,611,87,-7),(1217,395,668,102,-3),
            (1258,341,716,119,1),(1328,334,716,130,1),(1420,348,702,127,6),
            (1490,349,699,119,2),(1565,357,698,127,0),(1604,389,673,109,0),
            (1654,394,672,110,0)],front,without_sword,12,5,exp=.87)
    m.name='Obi'
    def belt(x,y):return 435+(x-530)*.22,1616+(y-1600)*.48
    m.loft([(1599,387,669,119,0),(1617,382,676,124,0),(1654,380,676,125,0),
            (1673,385,678,121,0)],front,belt,exp=.85)
    m.loft([(1625,455,478,7,126),(1645,432,495,22,131),(1685,437,491,27,126),
            (1704,452,472,12,127)],front,'linen',detail=14)
    m.ribbon([(465,1658,141),(435,1736,163),(392,1828,175),(366,1889,185)],
             [23,35,41,34],front,5)
    m.ribbon([(467,1655,145),(489,1737,167),(516,1811,162),(536,1854,171)],
             [22,41,37,26],front,6)
    m.name='Hakama'
    def drape(x,y,z,s,t):
        y+=np.clip((y-2330)/230,0,1)**3*(19*np.sin(t*11)+9*np.cos(18*t)+37*np.cos(2*t+1.2))
        return x,y,z
    def pants_back(x,y):
        u,v=rear(x,y)
        return np.clip(250+(u-1280)*.59,18,482),np.clip(172+(v-1150)*.34,345,642)
    m.loft([(1656,383,675,115,0),(1714,358,704,150,0),(1834,318,725,177,0),
            (2018,260,803,201,-9),(2189,243,853,214,-16),(2396,234,879,231,-9),
            (2509,234,903,237,0),(2542,244,866,227,0)],front,pants_back,
            23,17,detail=70,deform=drape,exp=.86,fit=(2400,2520,20))
    # Tail panels taper into ragged hems. Each has a convex cross-section.
    m.name='Haori'
    for row in [
        [(1668,379,393,4,48),(1804,312,372,42,51),(1970,235,307,60,52),(2112,146,264,66,70),
         (2176,124,224,62,73),(2220,141,191,34,80),(2291,138,144,2,84)],
        [(2102,201,257,11,16),(2212,155,242,42,24),(2340,127,182,22,21),(2372,124,127,2,18)],
        [(1666,653,672,4,14),(1822,671,727,42,7),(1930,694,781,68,12),(2078,744,906,86,36),
         (2138,791,937,70,50),(2238,853,961,45,66),(2311,933,950,17,70),(2366,952,958,2,71)],
        [(1923,745,773,4,61),(2010,794,874,41,82),(2102,865,950,29,53),(2148,946,978,7,52),(2159,974,977,2,51)]]:
        m.loft(row,front,'cloth',6,3,detail=23)
    m.name='Sleeves'
    if not carried:
        m.loft([(1236,356,394,14,7),(1277,319,416,63,9),(1363,263,390,82,6),
                (1447,200,369,110,5),(1537,185,331,86,8),(1595,202,286,55,14),
                (1641,219,236,8,18)],front,'cloth',6,6,fit=(1420,1634,16))
    else:
        def left_back(x,y):return 1280-(x-530)*.94, y-10
        m.loft([(1230,355,406,25,0),(1290,302,413,70,0),(1416,263,365,84,0),
                (1522,222,350,86,0),(1650,200,324,84,-12),(1716,224,279,26,-13)],
                lambda x,y:(1020-x,y),left_back,8,6)
    m.loft([(1231,639,665,13,0),(1251,617,707,65,-2),(1310,622,750,83,0),
            (1374,636,795,91,1),(1413,648,784,90,2),(1495,679,849,96,6),
            (1612,704,923,110,13),(1642,702,938,109,14),(1680,709,886,92,16),
            (1716,742,817,40,18)],front,rear,8,5,fit=(1325,1675,17))
    # Cuffs and frayed edges
    m.ribbon([(694,1656,52),(718,1698,84),(759,1714,79),(813,1709,54),
              (865,1664,72),(900,1644,67),(935,1641,18)],[7,10,12,11,9,7,3],'white')
    for x,y,z,dx,dy,w in [(720,1303,24,28,-14,14),(764,1404,15,40,-27,17),
                          (796,1467,13,37,13,18),(836,1660,28,38,22,15),
                          (746,1681,38,-20,27,17),(210,1529,6,-26,-28,15)]:
        if not carried or x>400:
            m.tube([(x,y,z),(x+dx*.65,y+dy*.35,z+4),(x+dx,y+dy,z+6)],[w,w*.48,1],'cloth',9)
    m.name='Tabi'
    for side in [-1,1]:
        x=352 if side<0 else 760
        m.loft([(2420,x-38,x+38,51,1),(2558,x-41,x+42,51,3),
                (2605,x-47,x+46,57,9),(2666,x-53,x+59,69,31)],'white','linen',detail=18)
        cen=np.array([x,2649,40.])
        def shoe(px,y,z):return cen+[px*.84+side*z*.46,y+.14*z,z*.84-side*px*.46]
        for name,rows in [('sole',[(-5,62,121),(8,69,134),(22,69,134),(27,63,124)]),
                          ('white',[(-80,37,49),(-52,52,68),(-33,58,100),(-20,60,124),(-4,61,124)])]:
            t=np.linspace(0,np.pi*2,49)
            m.surface([[shoe(w*np.cos(a),h,d*np.sin(a)+max(0,(d-50)*.64)) for a in t] for h,w,d in rows],name)
            for i in [0,-1]:
                h,w,d=rows[i]
                m.surface([[shoe(w*scale*np.cos(a),h,d*scale*np.sin(a)+max(0,(d-50)*.64)) for a in t] for scale in [1,0]],name)
        for k in [-1,1]:
            strap=[shoe(k*64,8,12),shoe(k*62,-37,46),shoe(k*41,-56,82),
                    shoe(k*13,-43,141),shoe(0,-31,169),shoe(0,1,182)]
            m.tube(strap,7,'brown')
            m.tube([p+[0,-3,3] for p in strap],3,'linen')
        for h in [8,23]:
            m.tube([shoe(69*np.cos(t),h,134*np.sin(t)+54) for t in np.linspace(0,2*np.pi,57)],2,'brown',8)
        for h in [-82,-74]:
            m.tube([shoe(45*np.cos(t),h,58*np.sin(t)-21) for t in np.linspace(0,np.pi*2,28)],4,'brown')

def hand(m,side):
    x=773 if side>0 else 253
    m.name='Hand_L' if side>0 else 'Hand_R'
    def skin(x,y):return (x,y) if side>0 else (1026-x,y)
    m.loft([(1620,x-31,x+33,40,11),(1714,x-28,x+34,37,17),
            (1780,x-32,x+30,34,29),(1848,x-48,x+30,39,39),
            (1881,x-38,x+22,28,39)],skin,'tan',detail=24)
    for j in range(4):
        xx=x+side*(-37+j*19)
        m.tube([(xx,1846,45),(xx-side*5,1873,49),
                (xx-side*11,1907-abs(j-1)*8,37),(xx-side*10,1900-abs(j-1)*8,11)],
                [11,12,10,7],'skin',16)
    m.tube([(x-side*26,1802,49),(x-side*46,1834,44),(x-side*54,1865,39),(x-side*49,1879,27)],
           [14,15,13,9],'skin')

def weapon(m,carried):
    m.name='Blade'
    # Sample the two blade contours along the curve. Build distinct bevels and a spine.
    upper=np.array([(303,1084),(368,1047),(520,982),(688,906),(801,855),
                    (955,792),(1060,763),(1142,762),(1218,769),(1276,781)],float)
    lower=np.array([(350,1250),(430,1205),(612,1111),(767,1029),(894,970),
                    (1014,907),(1110,862),(1177,828),(1231,802),(1276,782)],float)
    t=np.linspace(0,len(upper)-1,86)
    l=PchipInterpolator(np.arange(len(upper)),upper)(t)
    r=PchipInterpolator(np.arange(len(lower)),lower)(t)
    def depth(x):return -16-(x-260)*.38
    def pos(x,y,z=0):
        if carried:
            # Rotate about the grip into the diagonal rear sling.
            u=(x-260)*.903-(y-1240)*.43
            v=(x-260)*.43+(y-1240)*.903
            return np.array([415+u*.36+v*.94,1158+u*.99-v*.34,-147-u*.103+z])
        return np.array([x,y,depth(x)+z])
    for s in [-1,1]:
        section=np.array([pos(*(a*(1-k)+b*k),s*z)
                          for a,b in zip(l,r) for k,z in zip([0,.04,.29,.39,.8,1],[2,5,15,17,15,9])]).reshape(-1,6,3)
        m.surface(section[:,:2],'white', s>0)
        m.surface(section[:,1:3],'metal', s>0)
        m.surface(section[:,2:4],'steel', s>0)
        m.surface(section[:,3:],'cloth', s>0)
        if s==1:other=section
    for j in [0,-1]:
        m.surface([other[:,j],section[:,j]],'ink')
        m.surface([other[j],section[j]],'steel')
    m.name='Hilt'
    m.tube([pos(78,1347),pos(346,1194)],[21,22],'brown',24)
    m.tube([pos(70,1352),pos(84,1344)],[24,24],'gold',32)
    m.tube([pos(318,1211),pos(346,1194)],[25,30],'steel',32)
    for t in np.linspace(0,1,18):
        p=pos(78+t*252,1347-t*143)
        q=pos(90+t*252,1340-t*143)
        m.tube([p,q],[22,23],'linen' if int(t*17)%3==0 else 'white',24)
    m.name='Bindings'
    for i,j in [(4,8),(10,12),(27,31),(32,26),(39,45),(47,42)]:
        # Cloth winds over the front and behind the blade.
        a,b=l[i],r[j]
        path=[pos(*a,0),pos(*a,17),pos(*((a+b)/2),21),pos(*b,15),pos(*b,-15),
              pos(*((a+b)/2),-20),pos(*a,-17),pos(*a,0)]
        m.ribbon(path,34,'white',3,'brown')
        m.tube([path[1],path[2],path[3]],1.4,'linen',6)
    for knots in [[(76,1341),(68,1402),(82,1476),(66,1517),(78,1560)],
                  [tuple(r[42]),(917,997),(936,1073),(915,1112),(911,1158)],
                  [tuple(r[26]),(719,1127),(686,1171),(638,1195)]]:
        if carried:continue
        p=[np.array([x,y,depth(knots[0][0])+24+18*math.sin(i)]) for i,(x,y) in enumerate(knots)]
        anchor=pos(*knots[0],10)
        p=m.repair.root(p,anchor)
        d=np.arange(len(p))
        t=np.linspace(0,d[-1],len(p)*6)
        p=PchipInterpolator(d,p)(t)
        widths=np.interp(t,d,[22]+[34]*(len(d)-2)+[2])
        m.ribbon(p,widths,'white',3,'brown')
        m.tube(p+np.column_stack([-.48*widths,np.zeros_like(t),np.full_like(t,3)]),1.6,'brown',7)
    if not carried:
        m.name='Hand_R'
        # A single continuous forearm keeps its ink visible during the elbow bend.
        m.loft([(1208,224,275,33,-26),(1241,210,304,49,-19),(1299,206,270,39,3),
                (1360,197,263,40,38),(1411,192,279,52,84),
                (1474,191,272,46,107),(1510,218,250,23,101)],front,'tan',detail=40)
        for k in range(4):
            x=220+21*k; y=1230-11*k
            m.tube([(x-9,y+25,-38),(x-4,y,-25),(x+9,y-8,-7),
                    (x+22,y+3,9),(x+26,y+27,18),(x+23,y+35,11)],
                   [10,13,13,12,11,8],'skin',16)
        m.tube([(265,1287,10),(291,1267,19),(304,1240,12),(291,1226,7)],[15,16,13,10],'skin')

def generate(src,registration,out):
    sheet=canonical(src,registration)
    src.close()
    s=sheet.width/3200
    for name,rect in [('reference',(0,685,1330,2810)),('combat',(1520,1020,2640,2810)),
                      ('sling',(934,850,1610,2790))]:
        sheet.crop(tuple(round(k*s) for k in rect)).save(out/(name+'.png'))
    figure=Figure(sheet)
    sheet.close()
    head(figure)
    hand(figure,1)
    base=figure.parts.copy()
    mark=figure.repair.slot
    base_counts=figure.repair.counts.copy()
    stats={}
    for carried,name in [(False,'model'),(True,'sling')]:
        figure.repair.slot=mark
        figure.repair.counts=base_counts.copy()
        figure.parts=base.copy()
        clothes(figure,carried)
        if carried:hand(figure,-1)
        weapon(figure,carried)
        stats[name]=figure.export(out/(name+'.glb'))
        gc.collect()
    from sheet_combat import make_combat
    figure.repair.slot=mark
    figure.repair.counts=base_counts.copy()
    make_combat(figure,base)
    stats['combat']=figure.export(out/'combat.glb')
    detail=figure.details.records
    del figure,base,sheet
    gc.collect()
    from sheet_rig import attach, Binary
    from sheet_repair import inspect_export
    for name,info in stats.items():
        path=out/(name+'.glb')
        animated,info['rig']=attach(path.read_bytes(),name)
        path.write_bytes(animated)
        del animated
        info.update(inspect_export(Binary(path.read_bytes()),info['parts']))
    return dict(engine='sheet_swordsman',profile='swordsman_v3',registration=registration,
                detail=detail,
                variants=stats,visual_approval=False,**stats['model'])

if __name__=='__main__':
    src=load_rgb(sys.argv[1])
    out=Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    reg,single=analyse(src)
    if reg:
        result=generate(src,reg,out)
    elif single is not None:
        single.save(out/'subject.png')
        result={'engine':'isolated_subject'}
    else:
        result={'engine':'single'}
    print(json.dumps(result))

