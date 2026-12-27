# Python 3.12 | character_fit.py | CPU inference and anatomical registration
from pathlib import Path
import hashlib
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageOps

PACK=Path(__file__).parent/'vendor'/'character'
HASH={'movenet':'3dca9f6e5f8a64dc9935a5be06fd8bf81bf01e696c9c05c6f2a650e0a401b763',
      'u2netp':'309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8',
      'depth':'fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d'}


def infer(name,x):
    import onnxruntime as ort
    model=PACK/(name+'.onnx')
    with model.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=HASH[name]:
            raise ValueError('Modelo local inválido. Verifique '+model.name)
    options=ort.SessionOptions()
    options.intra_op_num_threads=3
    options.inter_op_num_threads=1
    options.enable_cpu_mem_arena=False
    options.enable_mem_pattern=False
    net=ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
    return net.run([net.get_outputs()[0].name],{net.get_inputs()[0].name:x})[0].squeeze()


def normalized(image,size):
    x=np.asarray(image.resize(size,Image.Resampling.LANCZOS),dtype='f')/255
    x=(x-[.485,.456,.406])/[.229,.224,.225]
    return np.ascontiguousarray(x.transpose(2,0,1)[None],dtype='f')


def resize(a,size):
    return np.asarray(Image.fromarray(a.astype('f')).resize(size,Image.Resampling.BILINEAR))


def extract(path,views=None):
    with Image.open(path) as src:
        if src.width*src.height>26000000:raise ValueError('Imagem acima de 26 megapixels.')
        image=ImageOps.exif_transpose(src)
        image.thumbnail((2048,2048),Image.Resampling.LANCZOS)
        rgba=image.convert('RGBA')
    alpha=np.asarray(rgba.getchannel('A'))
    bg=Image.new('RGB',image.size,'white')
    bg.paste(rgba,mask=rgba.getchannel('A'))
    rgb=np.asarray(bg)
    if np.mean(alpha<50)>.015:
        mask=alpha>95
        method='alpha'
    else:
        rim=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1])).astype('f')
        color=np.median(rim,axis=0)
        contrast=np.max(np.abs(rgb.astype('f')-color),axis=2)
        flat=contrast<21
        edge=np.zeros_like(flat);edge[[0,-1]]=True;edge[:,[0,-1]]=True
        solid=np.mean(flat[edge])>.86 or (np.mean(flat[edge])>.54 and flat.mean()>.32)
        if solid:
            # Remove smooth, neutral floor shadows that otherwise bridge separate feet.
            bottom=np.arange(bg.height)[:,None]/bg.height
            if color.min()>145 and np.ptp(color)<28:
                neutral=np.ptp(rgb,axis=2)<14
                darkening=color.mean()-rgb.mean(axis=2)
                flat|=(bottom>.855)&neutral&(darkening>=0)&(darkening<color.mean()*.34)
            # Only connected areas with a substantial interior are gaps. White
            # graphics and thin highlights inside clothing are part of the mesh.
            gap=nd.binary_erosion(flat,iterations=max(3,round(min(bg.size)*.012)))
            outside=nd.binary_propagation((edge&flat)|gap,mask=flat)
            mask=~outside
            mask=nd.binary_closing(mask,iterations=max(1,round(min(bg.size)*.004)),border_value=0) if not mask[edge].any() else mask
            method='contour'
        if not solid or mask.mean()<.018 or mask.mean()>.93:
            score=infer('u2netp',normalized(bg,(320,320)))
            if np.ptp(score)<.09:raise ValueError('Não encontrei um contorno confiável. Use fundo contrastante ou PNG transparente.')
            mask=resize((score-score.min())/np.ptp(score),bg.size)>.49
            method='U2NetP'
    labels,n=nd.label(mask)
    if not n:raise ValueError('Referência vazia ou sem figura separável.')
    area=np.bincount(labels.ravel())[1:]
    boxes=nd.find_objects(labels)
    candidates=[]
    for i in np.argsort(-area)[:32]:
        yy,xx=boxes[i]
        if area[i]<max(40,mask.size*.002):continue
        h,w=yy.stop-yy.start,xx.stop-xx.start
        candidates.append(((h**1.4)*np.sqrt(area[i])*(1.06-xx.start/bg.width*.12),i+1))
    if not candidates:raise ValueError('Figura pequena demais para estimar a geometria.')
    chosen=max(candidates)[1]
    lineup=sorted((boxes[i-1][1].start,i) for _,i in candidates
                  if boxes[i-1][0].stop-boxes[i-1][0].start>bg.height*.7
                  and boxes[i-1][1].stop-boxes[i-1][1].start>bg.height*.19)
    if len(lineup)>=2:
        chosen=lineup[0][1]
    main=labels==chosen
    yy,xx=boxes[chosen-1]
    if method=='contour' and len(lineup)>=2 and color.min()<243:
        # Segment one panel at full network resolution. A global color key
        # alone cuts pale prints and shoe soles out of dark garments.
        h=yy.stop-yy.start
        border=round(.15*h)
        left=max(0,xx.start-border)
        right=min(bg.width,xx.stop+border,(xx.stop+lineup[1][0])//2)
        top=max(0,yy.start-border)
        box=(left,top,right,min(bg.height,yy.stop+border))
        tile=bg.crop(box)
        score=infer('u2netp',normalized(tile,(320,320)))
        prob=resize((score-score.min())/max(.001,np.ptp(score)),tile.size)
        region=np.s_[top:box[3],left:right]
        raw=main[region]
        overlap=(raw&(prob>.5)).sum()/max(1,(raw|(prob>.5)).sum())
        if overlap>.75:
            matte=(prob>.49)|((prob>.21)&raw)
            matte=nd.binary_closing(matte,iterations=max(1,round(h*.004)))
            # Subpixel background slivers between the thighs or cuffs can
            # survive the network mask. Remove the connected matte fringe.
            similar=(contrast[region]<37)&(np.ptp(rgb[region],axis=2)<14)
            gaps=nd.binary_propagation((~matte)&similar,mask=similar)
            xgrid=np.arange(tile.width)-((xx.start+xx.stop)*.5-left)
            ygrid=np.arange(tile.height)[:,None]-(yy.start-top)
            gaps&=(ygrid<h*.85)&(ygrid>h*.45)&((abs(xgrid)<.052*h)|(ygrid>h*.51))
            matte&=~gaps
            islands,n=nd.label(matte)
            matte=islands==np.argmax(np.bincount(islands.ravel())[1:])+1
            main[region]=matte
            yy,xx=nd.find_objects(main.astype(np.uint8))[0]
            method='contour+U2NetP'
    # Retain only the connected subject, never the other figures on a sheet.
    bbox=(xx.start,yy.start,xx.stop,yy.stop)
    foreground=bg.crop(bbox)
    mask=main[yy,xx]
    # Preserve white shoes, eyes and garment ties bounded by ink.
    holes,n=nd.label(nd.binary_fill_holes(mask)&~mask)
    if n and method=='contour' and color.min()>242:
        counts=np.bincount(holes.ravel())
        mask=mask|((holes>0)&(counts[holes]<mask.size*.003))
    if min(mask.shape)<10 or mask.mean()>.995:
        raise ValueError('Silhueta ambígua ou cortada. Use uma figura com o contorno visível.')
    report=dict(segmentation=method,source_box=list(map(int,bbox)),figures=len(candidates),full_views=len(lineup),
                touches_frame=bool(yy.start==0 or yy.stop==bg.height or xx.start==0 or xx.stop==bg.width))
    if views is not None and len(lineup)>=3:
        from character_views import register
        matched=register(bg,labels,boxes,lineup,mask,report)
        if matched:views.update(matched)
    return foreground,mask,report


def pose(image,mask):
    square=Image.new('RGB',(256,256),(235,235,235))
    scale=230/max(image.size)
    size=tuple(max(1,round(v*scale)) for v in image.size)
    offset=np.array([(256-v)//2 for v in size])
    mat=Image.new('RGB',image.size,(235,235,235))
    mat.paste(image,mask=Image.fromarray(mask))
    square.paste(mat.resize(size,Image.Resampling.LANCZOS),tuple(offset))
    pred=infer('movenet',np.asarray(square,dtype=np.int32)[None])
    xy=(pred[:,[1,0]]*256-offset)/scale
    xy/=max(image.size)
    confidence=pred[:,2].copy()
    h,w=mask.shape
    dist=nd.distance_transform_edt(~mask)
    pixels=xy*max(w,h)
    clipped=np.clip(pixels,[0,0],[w-1,h-1])
    gap=dist[clipped[:,1].astype(int),clipped[:,0].astype(int)]+np.linalg.norm(clipped-pixels,axis=1)
    confidence[gap>.075*max(h,w)]*=.1
    return xy,confidence


def fit(image,mask,mode,report):
    pts,conf=pose(image,mask)
    size=np.array(image.size)/max(image.size)
    shoulder=pts[5:7].mean(0)
    hip=pts[11:13].mean(0)
    upper=min(conf[5:7])>.19 and np.linalg.norm(pts[5]-pts[6])>.075
    trunk=hip[1]-shoulder[1]
    lower=(min(conf[11:13])>.17 and trunk>.105 and np.mean(conf[13:])>.21
           and min(conf[15:17])>.13 and pts[15:17,1].mean()-hip[1]>.14)
    human=(upper and (np.mean(conf[:5])>.22 or lower) and np.mean(conf[:11])>.23)
    report['landmarks']=int((conf>.25).sum())
    report['confidence']=np.round(conf.astype(float),3).tolist()
    if mode=='creature' or (not human and mode!='humanoid'):
        report['anatomy']='adaptive'
        return None
    if not human:
        raise ValueError('Ombros e tronco não identificados. Use o modo automático ou uma vista frontal.')
    report['anatomy']='humanoid' if lower else 'bust'
    report['face_points']=pts[:5].round(6).tolist()
    if not lower:
        hip=np.array([shoulder[0],max(shoulder[1]+.02,size[1]*.91)])
    face=pts[0] if conf[0]>.21 else shoulder-[0,max(.08,shoulder[1]*.55)]
    joints={}
    def add(key,parent,p):
        p=np.clip(p,[0,0],size)
        joints[key]=(parent,np.array([(p[0]-size[0]/2)*1.8,(size[1]-p[1])*1.8,0.]))
    add('Hips',None,hip)
    for key,parent,v in [('Spine','Hips',.30),('Spine1','Spine',.62),('Spine2','Spine1',.94)]:
        add(key,parent,hip*(1-v)+v*shoulder)
    add('Neck','Spine2',shoulder*.73+face*.27)
    add('Head','Neck',shoulder*.18+face*.82)
    for index,label,sign in [(0,'Left',1),(1,'Right',-1)]:
        side=index if pts[5,0]>pts[6,0] else 1-index
        arm=pts[5+side]
        elbow=pts[7+side] if conf[7+side]>.18 else arm+[sign*.035,max(.13,trunk*.5)]
        hand=pts[9+side] if conf[9+side]>.18 else elbow+[sign*.035,max(.13,trunk*.5)]
        add(label+'Shoulder','Spine2',(arm+shoulder)/2)
        add(label+'Arm',label+'Shoulder',arm)
        add(label+'ForeArm',label+'Arm',elbow)
        add(label+'Hand',label+'ForeArm',hand)
        if lower:
            top=pts[11+side]
            foot=pts[15+side]
            knee=pts[13+side] if conf[13+side]>.18 else (top+foot)/2
            add(label+'UpLeg','Hips',top)
            add(label+'Leg',label+'UpLeg',knee)
            add(label+'Foot',label+'Leg',foot)
            add(label+'ToeBase',label+'Foot',foot+[sign*.015,.03])
            joints[label+'ToeBase'][1][2]=.068
    return joints


def depth_map(image,mask,size):
    aspect=np.array(image.size)/max(image.size)
    network=tuple(max(112,round(32*x)*14) for x in aspect)
    subject=Image.new('RGB',image.size,(183,183,183))
    subject.paste(image,mask=Image.fromarray(mask))
    depth=infer('depth',normalized(subject,network))
    z=resize(depth,size)
    valid=resize(mask,size)>.5
    lo,hi=np.percentile(z[valid],[3,97])
    return np.clip((z-lo)/max(hi-lo,.001),0,1)

