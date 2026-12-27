# Python 3.12 | character_anatomy.py | anatomical cross sections in camera space
import numpy as np
from scipy import ndimage as nd
from PIL import Image

def head_fit(report,dim,width):
    nose,l,r,ear1,ear2=np.array(report['face_points'])*dim
    center=(l+r)*.5
    radius=np.clip(max(np.linalg.norm(ear1-ear2)*.57,np.linalg.norm(l-r)*1.36),.225*width,.395*width)
    return nose,center,radius


def project(bones,size):
    pixels=max(size)/1.8
    return {k:np.array([size[0]/2+p[0]*pixels,size[1]-p[1]*pixels]) for k,(_,p) in bones.items()}


def sculpt_profile(bones,size,dist,front,back,report):
    """Fit the sagittal facial contour to the eye line, chin and shoulder span."""
    p=project(bones,size)
    sh=(p['LeftArm']+p['RightArm'])*.5
    width=np.linalg.norm(p['LeftArm']-p['RightArm'])
    nose,eye,r=head_fit(report,max(size),width)
    if not .65*r<sh[1]-eye[1]<3.8*r:return
    y,x=np.indices(dist.shape,dtype='f')-2.5
    v=(y-eye[1])/np.clip(.77*(sh[1]-eye[1]),1.18*r,1.82*r)
    u=(x-eye[0])/r
    a=np.interp(v,[-1.35,-.84,-.32,-.10,.08,.28,.51,.68,.83,.96,1.06,1.2],
                  [.35,.83,.94,.98,.94,.97,.96,.91,.89,.80,.53,.37])
    nose_rise=.137*np.exp(-((x-nose[0])/(.17*r))**2-((y-nose[1])/(.23*r))**2)
    jaw_width=np.interp(v,[-1.,0,.52,.9,1.25],[1.08,1.07,1.,.84,.64])
    surface=r*(a*np.sqrt(np.maximum(.035,1-(u/jaw_width)**2)) + nose_rise)
    influence=(np.clip((v+1.1)/.58,0,1)*np.clip((1.24-v)/.22,0,1)*
               np.clip((1.02-abs(u)/jaw_width)/.29,0,1)*np.clip(dist/3,0,1))
    target=np.maximum(surface,back+2.1)
    front[:]=front*(1-influence)+target*influence
    report['face_profile']='eye_nose_jaw'


def anatomical_field(bones,size,dist,center,half,relief,report):
    p=project(bones,size)
    y,x=np.indices(dist.shape,dtype='f')-2.5
    shoulder=(p['LeftArm']+p['RightArm'])/2
    hip=p['Hips']
    width=np.clip(np.linalg.norm(p['LeftArm']-p['RightArm']),.12*max(size),.48*max(size))
    head=p['Head']
    field=np.zeros_like(x)
    depth=np.zeros_like(x)
    def section(a,b,r1,r2,fat=1,z1=0,z2=0):
        nonlocal field,depth
        v=b-a
        t=np.clip(((x-a[0])*v[0]+(y-a[1])*v[1])/max(v@v,.0001),0,1)
        radius=r1+(r2-r1)*t
        q=((x-a[0]-v[0]*t)**2+(y-a[1]-v[1]*t)**2)
        part=np.sqrt(np.maximum(0,radius**2-q))*fat
        depth=np.where(part>field,z1+t*(z2-z1),depth)
        field=np.maximum(field,part)
    neck=p['Neck']
    section(shoulder,neck,width*.24,width*.20)
    section(shoulder,p['Spine1'],.565*width,.54*width,.65)
    field*=np.clip((y-shoulder[1])/(.29*width)+1,0,1)
    section(p['Spine1'],hip,.52*width,.45*width,.67)
    section(hip-[width*.15,0],hip+[width*.15,0],width*.34,width*.34,.89)
    # Measure skull radius at the eye line independently of the garment.
    nose_pos,eye,skull=head_fit(report,max(size),width)
    cranium=eye-[0,.33*skull]
    section(cranium,eye+[0,.24*skull],skull,.90*skull,1.06,-.08*skull,0)
    for side,sign in [('Left',1),('Right',-1)]:
        elbow=p[side+'ForeArm']
        hand=p[side+'Hand']
        lifted=hand[1]<elbow[1]
        reach=.39*width if lifted else .14*width
        section(p[side+'Arm'],elbow,.25*width,.19*width,.94,0,.10*width)
        section(elbow,hand,.18*width,.105*width,1,.1*width,reach)
        section(hand,hand+[0,.12*width],.13*width,.1*width,1,reach,reach)
        if side+'Foot' in p:
            knee=p[side+'Leg']
            foot=p[side+'Foot']
            section(p[side+'UpLeg'],knee,.26*width,.19*width,1,0,.06*width)
            section(knee,foot,.19*width,.12*width,1,.06*width,0)
            section(foot,foot+[sign*width*.08,width*.15],.125*width,.125*width,1.47,0,.15*width)
    # Soft union plus a fitted cloth allowance, never a second coincident skin.
    edge=np.clip(dist/(width*.103),0,1)
    shape=nd.gaussian_filter(field,1.3)
    fullness=np.clip(shape/(width*.16),0,1)
    base=np.minimum(half,width*.41)
    cloth=np.minimum(base*.82,width*.255)
    region=np.clip((y-hip[1])/(.32*width),0,1)
    folds=1+region*.056*np.sin((x-hip[0])*45/width+.005*y)
    body=np.maximum(shape,cloth)*folds
    half=(body*.86+base*.14)*np.sqrt(edge)
    # Harden the tip of the nose and round the cheek rather than inflating the face.
    dx=(x-nose_pos[0])/skull
    dy=(y-nose_pos[1])/skull
    nose=skull*.19*np.exp(-(dx/.16)**2-(dy/.29)**2)
    head_zone=np.clip((shoulder[1]-y)/(.22*width),0,1)
    dome=np.sqrt(np.maximum(0,1-((x-eye[0])/skull)**2-((y-eye[1]+.12*skull)/(1.3*skull))**2))
    jaw=np.sqrt(np.maximum(0,1-((x-eye[0])/(.80*skull))**2-((y-eye[1]-.50*skull)/(.73*skull))**2))
    half=half*(1-head_zone)+np.maximum(cloth,skull*np.maximum(dome,.84*jaw))*head_zone
    center+=head_zone*jaw*skull*.22
    half=nd.gaussian_filter(half,1.55)
    center=center*.52+nd.gaussian_filter(depth*fullness,2)
    if 'LeftFoot' in p:
        ankle=(p['LeftFoot'][1]+p['RightFoot'][1])*.5
        shoe=np.clip((y-ankle+.08*width)/(.20*width),0,1)
        shoe=shoe*shoe*(3-2*shoe)
        forward=np.minimum(.157*width,.058*max(size))
        center+=shoe*forward*.72
        half+=shoe*forward*np.sqrt(np.clip(dist/(width*.085),0,1))
        for side in ('Left','Right'):
            hand=p[side+'Hand']
            finger=np.exp(-((x-hand[0])/(.14*width))**2-((y-hand[1]-.28*width)/(.32*width))**2)
            half=np.maximum(half,width*.142*finger*np.sqrt(edge))
    # Give the torso a rounded chest and preserve depth towards the flanks.
    torso=np.clip((y-shoulder[1]+.2*width)/(.25*width),0,1)*np.clip((hip[1]-y+.25*width)/(.3*width),0,1)
    half*=1+.16*torso
    report['fitted_sections']=int(16 if 'LeftFoot' in p else 10)
    # Recover limb and clothing cross-sections even where the network
    # predicts an almost constant depth across a dark garment.
    rounded=np.zeros_like(half)
    for i,scan in enumerate(dist>0):
        ends=np.flatnonzero(np.diff(np.r_[False,scan,False]))
        for lo,hi in ends.reshape(-1,2):
            radius=(hi-lo)*.5
            if radius<2:continue
            u=(np.arange(lo,hi)-lo+.5)/radius-1
            scale=.99 if i<eye[1]+.74*skull else (.69 if radius>.39*width else .87)
            bound=width*(.37 if i<hip[1] else .34)
            if i<eye[1]+.74*skull:bound=skull*1.09
            if radius>.57*width and i>shoulder[1]-.2*width and i<hip[1]:
                continue
            rounded[i,lo:hi]=min(radius*scale,bound)*np.sqrt(np.maximum(0,1-u*u))
    rounded=nd.gaussian_filter(rounded,(3.5,1.2))
    factor=np.clip((y-shoulder[1]+.22*width)/(.35*width),0,1)
    half=np.maximum(half,rounded*(.92+.08*factor))
    half=nd.gaussian_filter(half,(1.5,1.15))
    # Smooth vertical transitions at the armpits and crotch across split rows.
    field=nd.gaussian_filter(half,(.072*width,1.25))
    half=half*.48+field*.52
    # Center the mass of the cranium behind the eyes.
    center-=head_zone*dome*.09*skull
    return nd.gaussian_filter(center,2),half,relief*.52+nose


def material_views(rgb,mask,bones,report):
    # Remove bright matte halos at the silhouette before sampling oblique angles.
    h,w=mask.shape
    pixel=max(1,max(w,h)/420)
    d=nd.distance_transform_edt(mask)
    interior=d>pixel*(2.7 if report.get('views') else 1.65)
    if not interior.any():interior=mask
    iy,ix=nd.distance_transform_edt(~interior,return_distances=False,return_indices=True)
    inset=rgb[iy,ix].astype('f')
    alpha=np.clip((d-pixel*(1.5 if report.get('views') else .45))/(pixel*1.4),0,1)[:,:,None]
    front=rgb.astype('f')*alpha+inset*(1-alpha)
    # Synthesize the hidden fabric from lateral strips of the same garment.
    # A central panel uses mirrored panels to avoid repeating chest insignia.
    rear=front.copy()
    if bones and 'LeftArm' in bones:
        p=project(bones,(w,h))
        sh=(p['LeftArm']+p['RightArm'])/2
        width=np.linalg.norm(p['LeftArm']-p['RightArm'])
        nose,c,radius=head_fit(report,max(w,h),width)
        collar=round(min(sh[1],c[1]+1.18*radius))
        # Estimate local hair pigment above the brows. Never extend facial pixels down the back.
        xx0,xx1=np.clip(np.round(c[0]+np.array([-.64,.64])*radius).astype(int),0,w)
        yy0,yy1=np.clip(np.round(c[1]-np.array([.92,.50])*radius).astype(int),0,h)
        # The visible forehead can occupy the whole strip above the eyes.
        # Sample along the actual crown and exclude the background fringe.
        crown=mask.argmax(axis=0)
        columns=np.arange(w)
        band=(np.arange(h)[:,None]-crown)
        sample=(band>.06*radius)&(band<.29*radius)&(d>pixel*1.4)
        sample&=(abs(columns-c[0])<.86*radius)&(np.arange(h)[:,None]<c[1])
        pigment=front[sample]
        if not pigment.size:pigment=front[yy0:yy1,xx0:xx1].reshape(-1,3)
        hair=np.median(pigment,axis=0) if pigment.size else np.array([64,47,38])
        report['crown_rgb']=hair.astype(int).tolist()
        # Sample the fabric below the chest to suppress mirrored jewelry/logos.
        y0,y1=np.clip(np.round([sh[1]+width*.33,p['Hips'][1]-.12*width]).astype(int),0,h)
        x0,x1=np.clip(np.round(sh[0]+np.array([-.31,.31])*width).astype(int),0,w)
        fabric=front[y0:y1,x0:x1].reshape(-1,3)
        base=np.median(fabric,axis=0) if fabric.size else None
        rng=np.random.default_rng(29)
        strand=nd.gaussian_filter1d(rng.normal(size=w),max(w/800,.6))
        for row in range(h):
            cols=np.where(mask[row])[0]
            if not len(cols):continue
            if c[1]-1.7*radius<=row<collar:
                v=(row-c[1])/radius
                inside=cols[abs(cols-c[0])<radius*(1.12-.24*max(0,v))]
                if len(inside):
                    u=(inside-c[0])/radius
                    arc=u*(1+.23*v*v)+.037*np.sin(4*u+2*v)
                    index=np.clip((c[0]+arc*radius).astype(int),0,w-1)
                    sheen=np.exp(-((v+.48+.27*u*u)/.24)**2)
                    braid=np.maximum(0,np.cos(32*arc+.47*np.sin(46*v+16*arc)))
                    shade=.86-.16*v-.12*u*u+.30*braid+.12*strand[index]
                    value=hair*shade[:,None]+(sheen*braid)[:,None]*np.minimum(38,hair*.62+8)
                    blend=np.clip((v+1.49)*4,0,1)*np.clip((1.12-abs(u))*8,0,1)
                    rear[row,inside]=front[row,inside]*(1-blend[:,None])+value*blend[:,None]
            elif collar<=row<p['Hips'][1] and base is not None:
                center=np.interp(row,[collar,max(collar+1,p['Hips'][1])],[sh[0],p['Hips'][0]])
                u=(cols-center)/width
                blend=np.clip((.47-abs(u))/.09,0,1)[:,None]
                src=np.clip(center+width*(u*.84),0,w-1).astype(int)
                v=(row-sh[1])/max(1,width)
                panel=base*(.98-.38*u*u+.085*np.cos(22*u+3*v))[:,None]
                panel+=np.clip(front[row,src]-base,-.28*base,0)*.35
                rear[row,cols]=front[row,cols]*(1-blend)+panel*blend
    else:
        rear=(front+front[iy,np.clip(2*ix-np.arange(w),0,w-1)])*.5
    # Saturated texels stay local to the silhouette. No low-frequency backdrop.
    return Image.fromarray(np.uint8(np.clip(front,0,255))),Image.fromarray(np.uint8(np.clip(rear*.95,0,255)))

