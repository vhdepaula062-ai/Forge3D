# Python 3.12 | character_views.py | orthographic turnaround registration
import numpy as np
from PIL import Image
from scipy import ndimage as nd

def span(mask):
    return mask.argmax(axis=1),mask.shape[1]-1-mask[:,::-1].argmax(axis=1)

def register(bg,labels,boxes,lineup,front,report):
    # Accept a front/back pair with a much narrower side view. Repeated
    # action poses must not be mistaken for the back of the head.
    if len(lineup)<3:return None
    h,w=front.shape
    candidates=[]
    for _,i in lineup[1:]:
        y,x=boxes[i-1]
        if abs((y.stop-y.start)/h-1)>.07:continue
        area=labels[y,x]==i
        holes,n=nd.label(nd.binary_fill_holes(area)&~area)
        if n:area|=(holes>0)&(np.bincount(holes.ravel())[holes]<area.size*.004)
        candidates.append((area.shape[1]/w,area,bg.crop((x.start,y.start,x.stop,y.stop)),[x.start,y.start,x.stop,y.stop]))
    narrow=[item for item in candidates if .29<item[0]<.74]
    wide=[item for item in candidates if .84<item[0]<1.16]
    if len(narrow)!=1 or len(wide)!=1:return None
    _,rear,back,rect=wide[0]
    rear=np.asarray(Image.fromarray(rear[:,::-1]).resize((w,h),Image.Resampling.NEAREST))
    iou=(front&rear).sum()/max(1,(front|rear).sum())
    if iou<.76:return None
    _,profile,side,side_box=narrow[0]
    # Foot direction is robust to spiky hair and profile noses.
    a,b=span(profile)
    center=np.median((a+b)[len(a)//3:len(a)*2//3])*.5
    facing_left=np.median((a+b)[int(.945*len(a)):])*.5<center
    profile=profile[:,::-1] if facing_left else profile
    side=side.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if facing_left else side
    report['views']=dict(rear_box=rect,side_box=side_box,mirror_profile=bool(facing_left),
                         silhouette_iou=round(float(iou),4),layout='front_back_profile')
    back=back.transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((w,h),Image.Resampling.LANCZOS)
    return dict(back=back,rear=rear,side=side,profile=profile)

def color_gutter(im,mask):
    inner=nd.binary_erosion(mask,iterations=max(1,len(mask)//180))
    idx=nd.distance_transform_edt(~inner,return_indices=True,return_distances=False)
    return np.asarray(im)[idx[0],idx[1]]

def align_back(views,mask):
    rear=views['rear']
    rgb=color_gutter(views['back'],rear)
    target=np.asarray(Image.fromarray(mask).resize(views['back'].size,Image.Resampling.NEAREST))
    # Align corresponding runs so sleeve pixels stay on sleeves.
    result=np.empty_like(rgb)
    for row,(dst,src) in enumerate(zip(target,rear)):
        a=np.flatnonzero(dst)
        b=np.flatnonzero(src)
        if not a.size or not b.size:
            result[row]=rgb[row]
            continue
        gaps_a=np.split(a,np.where(np.diff(a)>3)[0]+1)
        gaps_b=np.split(b,np.where(np.diff(b)>3)[0]+1)
        if len(gaps_a)!=len(gaps_b):
            result[row]=rgb[row]
            continue
        xp=np.concatenate([np.array([g[0],g[-1]]) for g in gaps_a])
        fp=np.concatenate([np.array([g[0],g[-1]]) for g in gaps_b])
        index=np.rint(np.interp(np.arange(len(dst)),xp,fp)).astype(int)
        result[row]=rgb[row,index]
    return Image.fromarray(result)

def bounds(profile,height):
    l,r=span(profile)
    v=np.linspace(0,len(l)-1,height)
    return np.array([np.interp(v,np.arange(len(l)),nd.gaussian_filter1d(x.astype(float),3)) for x in (l,r)])

def fit_depth(views,contours,front,back):
    height=len(contours)-6
    profile=views['profile']
    a,b=bounds(profile,height)
    # A profile illustration often draws the far foot a few pixels higher.
    # Use the near sole, keeping a single smooth envelope through the ankle.
    k=int(height*.91)
    a[k:]=np.interp(np.arange(k,height),[k,int(height*.97),height-1],
                    [a[k],np.min(a[k:]),np.percentile(a[k:],35)])
    b[k:]=np.interp(np.arange(k,height),[k,int(height*.97),height-1],
                    [b[k],np.max(b[k:]),np.percentile(b[k:],65)])
    # Use profile width and centerline as the measured depth envelope.
    midpoint=np.median((a+b)[height//4:3*height//4])*.5
    projected=height/len(profile)
    a,b=nd.gaussian_filter1d(np.stack([a,b]),height*.012,axis=1)
    for row,(l,r) in enumerate(zip(a,b),3):
        m=contours[row]
        if not m.any():continue
        zlo=back[row,m].min()
        zhi=front[row,m].max()
        factor=np.clip((r-l)*projected/max(zhi-zlo,.01),.69,1.9)
        offset=np.clip((.5*(l+r)-midpoint)*projected,-.058*height,.058*height)
        for layer in (front,back):
            layer[row]=(layer[row]-(zlo+zhi)*.5)*factor+offset
    for layer in (front,back):
        layer[:]=nd.gaussian_filter1d(layer,1.65,axis=0)

def profile_uv(views,xyz,uv):
    profile=views['profile']
    rows=300
    r=np.clip(np.rint(uv[:,1]*(rows-1)).astype(int),0,rows-1)
    lo=np.full(rows,np.inf)
    hi=np.full(rows,-np.inf)
    np.minimum.at(lo,r,xyz[:,2]);np.maximum.at(hi,r,xyz[:,2])
    valid=np.flatnonzero(np.isfinite(lo))
    lo,hi=[nd.gaussian_filter1d(np.interp(np.arange(rows),valid,z[valid]),1.1) for z in (lo,hi)]
    t=np.clip((xyz[:,2]-lo[r])/np.maximum(.001,hi[r]-lo[r]),0,1)
    left,right=bounds(profile,rows)
    return (left[r]+(right[r]-left[r])*t)/profile.shape[1]
