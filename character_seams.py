# Python 3.12 | character_seams.py | release arms touching the body in frontal poses
import numpy as np
from scipy import ndimage as nd
from character_anatomy import project

def release(image,mask,bones,report):
    cuts=[]
    if not bones or 'LeftFoot' not in bones:
        return mask,cuts
    p=project(bones,image.size)
    w,h=image.size
    shoulder=np.linalg.norm(p['LeftArm']-p['RightArm'])
    if shoulder<32 or shoulder>.38*h:return mask,cuts
    rgb=np.asarray(image,dtype='f')
    grey=rgb.mean(2)
    contrast=nd.gaussian_filter(np.abs(np.gradient(grey,axis=1)),1.15)
    for side,sign in [('Left',1),('Right',-1)]:
        a,b,c,d=[p[side+k] for k in ('Arm','ForeArm','Hand','UpLeg')]
        if not (a[1]<b[1]<c[1] and abs(c[1]-d[1])<.33*shoulder
                and (c[0]-d[0])*sign>.19*shoulder and abs(c[0]-b[0])<.25*shoulder):
            continue
        lo=round(a[1]+shoulder*.29)
        hi=min(h,round(c[1]+shoulder*.55))
        rows=np.arange(lo,hi)
        if len(rows)<15:continue
        center=np.interp(rows,[lo,b[1],c[1],hi],[a[0]-.034*sign*shoulder,b[0]-.169*sign*shoulder,c[0]-.149*sign*shoulder,c[0]+.11*sign*shoulder])
        delta=(np.arange(w)[None]-center[:,None])/shoulder
        confidence=~mask[rows]
        # Require an existing gap close to the wrist before extending it.
        anchor=confidence&(abs(delta)<.07)&(abs(rows-c[1])[:,None]<.28*shoulder)
        if anchor.any(1).sum()<max(3,.046*shoulder):continue
        cost=240*delta**2+np.clip(grey[rows]/64,0,1.4)-np.clip(contrast[rows]/12,0,1.6)
        cost[confidence]=240*delta[confidence]**2-2.4
        score=cost[0].copy()
        links=[]
        for line in cost[1:]:
            prev=np.pad(score,2,constant_values=np.inf)
            values=np.stack([prev[k:k+w]+.14*abs(k-2) for k in range(5)])
            links.append(values.argmin(0)-2)
            score=line+values.min(0)
        seam=np.zeros(h,dtype='f')
        seam[hi-1]=score.argmin()
        for row in range(hi-1,lo,-1):
            j=int(seam[row])
            seam[row-1]=j+links[row-1-lo][j]
        seam[:lo]=seam[lo]
        seam[hi:]=seam[hi-1]
        seam=nd.gaussian_filter1d(seam,max(1,.009*shoulder))
        # Follow the inside edge of chromatically distinct hands, then pass
        # underneath the fingertips before returning to the outer contour.
        wrist=round(c[1])
        stripe=(abs(np.arange(w)-c[0])<.24*shoulder)
        roi=(np.arange(h)[:,None]>=wrist)&(np.arange(h)[:,None]<hi)&stripe
        chroma=np.ptp(rgb,axis=2)
        vivid=roi&mask&(chroma>np.maximum(22,grey*.27))
        groups,n=nd.label(nd.binary_closing(vivid,iterations=2))
        if n:
            largest=groups==np.argmax(np.bincount(groups.ravel())[1:])+1
            ys=np.where(largest.any(1))[0]
            if len(ys)>.19*shoulder and ys[0]-wrist<.18*shoulder:
                edge=np.array([np.where(largest[row])[0][0 if sign==1 else -1] for row in ys])
                pad=max(3,h/180)
                seam[ys]=edge-sign*pad
                seam[wrist:ys[0]]=np.linspace(seam[wrist],seam[ys[0]],ys[0]-wrist)
                end=min(h-1,ys[-1]+round(.11*shoulder))
                seam[ys[-1]:end+1]=np.linspace(seam[ys[-1]],c[0]+.08*sign*shoulder,end-ys[-1]+1)
                seam[end:]=seam[end]
                seam=nd.gaussian_filter1d(seam,max(1,h/265))
                hi=end+1
                rows=np.arange(lo,hi)
        width=np.clip((rows-lo)/(.10*shoulder),.1,1)*max(1.6,h/246)
        # Measure the clearance perpendicular to the cut. A horizontal width
        # collapses where the seam turns under the fingertips during meshing.
        width*=np.sqrt(1+np.gradient(seam[rows])**2)
        test=mask.copy()
        test[rows]&=abs(np.arange(w)-seam[rows,None])>width[:,None]
        ids,n=nd.label(test)
        biggest=np.argmax(np.bincount(ids.ravel())[1:])+1
        test=ids==biggest
        if test.sum()<mask.sum()*.97:continue
        if not test[int(np.clip(c[1],0,h-1)),int(np.clip(c[0],0,w-1))]:continue
        mask=test
        cuts.append((side,sign,lo,hi,seam))
    report['released_arms']=[item[0] for item in cuts]
    return mask,cuts

def isolate(weights,xyz,names,cuts,size):
    w,h=size
    y=np.clip(np.rint(h-xyz[:,1]*h/1.8).astype(int),0,h-1)
    x=xyz[:,0]*h/1.8+w*.5
    for side,sign,start,end,seam in cuts:
        arm=(sign*(x-seam[y])>0)&(y<end)
        fade=np.clip((y-start+.035*h)/(.07*h),0,1)
        for j,name in enumerate(names):
            member=name.startswith(side) and name.endswith(('Shoulder','Arm','Hand'))
            weights[:,j]*=1-fade*(arm!=member)*((x-w/2)*sign>0 if not member else True)

