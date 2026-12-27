# Python 3.12 | character_cloth.py | continuous skin for divided ankle-length garments
import numpy as np
from scipy import ndimage as nd


def long_garment(mask):
    h,w=mask.shape
    widths=mask.sum(1)
    hem=np.median(widths[int(h*.77):int(h*.85)])
    if hem<.26*h or hem<.67*w:return False
    center=mask[int(h*.57):int(h*.71),int(w*.46):int(w*.54)]
    return center.mean()>.82


def cloth_weights(xyz,bones,mask):
    names=list(bones)
    out=np.zeros((len(xyz),len(names)),dtype='f')
    x,y=xyz[:,:2].T
    def put(name,v):out[:,names.index(name)]+=v
    def ease(a,b,v):
        t=np.clip((v-a)/(b-a),0,1)
        return t*t*(3-2*t)
    h,w=mask.shape
    unit=1.8/h
    j={k:p for k,(_,p) in bones.items()}
    shoulder=(j['LeftArm']+j['RightArm'])*.5
    hip=j['Hips']
    kneey=(j['LeftLeg'][1]+j['RightLeg'][1])*.5
    elbow=(j['LeftForeArm'][1]+j['RightForeArm'][1])*.5
    wrist=(j['LeftHand'][1]+j['RightHand'][1])*.5
    joint_width=np.linalg.norm(j['LeftArm']-j['RightArm'])
    midpoint=hip[0]
    row=np.clip(np.rint(h-y/unit).astype(int),0,h-1)
    # Find the two background corridors separating forearms from fabric.
    corridors=[]
    for i in range(h):
        spans=np.flatnonzero(np.diff(np.r_[False,mask[i],False])).reshape(-1,2)
        spans=spans[(spans[:,1]-spans[:,0])>.012*h]
        if len(spans)!=3 or not .21<i/h<.64:continue
        corridors.append((i,(spans[0,1]+spans[1,0])*.5,(spans[1,1]+spans[2,0])*.5))
    if len(corridors)<h*.055:return None
    rows,left,right=np.array(corridors).T
    arm_total=0
    for label,sign,edge in [('Left',1,right),('Right',-1,left)]:
        path=(np.interp(np.arange(h),rows,edge)-w*.5)*unit
        path=nd.gaussian_filter1d(path,1.7)
        gap=sign*(x-path[row])
        # The sleeve and the hand have no connection to the waist below the armpit.
        width=.012+.083*ease(1.8-rows[0]*unit,shoulder[1],y)
        arm=ease(-width,width,gap)*ease(shoulder[1]+.045,elbow+.04,y)
        arm*=ease(1.8-rows[-1]*unit-.027,1.8-rows[-1]*unit+.003,y)
        arm_total=arm_total+arm
        fore=ease(elbow+.112,elbow-.101,y)
        hand=ease(wrist+.063,wrist-.059,y)
        put(label+'Arm',arm*(1-fore))
        put(label+'ForeArm',arm*fore*(1-hand))
        put(label+'Hand',arm*fore*hand)
    body=np.clip(1-arm_total,0,1)
    head=ease(j['Neck'][1]-.03,j['Head'][1]-.013,y)
    neck=ease(shoulder[1]-.018,j['Neck'][1]+.045,y)
    put('Head',head*body)
    put('Neck',(1-head)*neck*body)
    torso=(1-head)*(1-neck)*body
    spine=ease(hip[1],j['Spine1'][1],y)
    chest=ease(j['Spine'][1],shoulder[1],y)
    put('Spine2',chest*torso)
    put('Spine1',(1-chest)*spine*torso)
    parent=torso*(1-chest)*(1-spine)
    pants=ease(hip[1]+.04,hip[1]-.24,y)
    put('Hips',parent*(1-pants))
    knee=ease(kneey+.158,kneey-.18,y)
    side=ease(-joint_width*.88,joint_width*.88,x-midpoint)
    for name,frac in [('Left',side),('Right',1-side)]:
        foot=ease(j[name+'Foot'][1]+.10,j[name+'Foot'][1]-.027,y)
        leg=parent*pants*frac
        put(name+'UpLeg',leg*(1-knee))
        put(name+'Leg',leg*knee*(1-foot))
        put(name+'Foot',leg*knee*foot)
    return out
