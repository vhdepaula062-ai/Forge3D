# Python 3.12 | motion_guard.py | post-skin deformation and contact checks
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d


def continuous(q):
    a=q.as_quat()
    dots=np.sum(a[:-1]*a[1:],axis=1)
    a[1:]*=np.cumprod(np.where(dots<0,-1.,1.))[:,None]
    return a


def segment_clearance(a,b,c):
    v=b-a
    t=np.clip(((c-a)*v).sum(1)/np.maximum((v*v).sum(1),1e-8),0,1)
    return np.linalg.norm(c-a-t[:,None]*v,axis=1)


class Guard:
    """Test the deformation of high-risk faces and separation of articulated volumes."""
    def __init__(self,g,bones):
        self.bones=bones
        self.names=list(bones)
        self.n=len(self.names)
        self.info={}
        samples=[]
        for node in g.doc['nodes']:
            if 'mesh' not in node:continue
            for prim in g.doc['meshes'][node['mesh']]['primitives']:
                attr=prim['attributes']
                ids=g.read(attr['JOINTS_0'])
                w=g.read(attr['WEIGHTS_0'])
                x=g.read(attr['POSITION'])
                f=g.read(prim['indices']).reshape(-1,3)
                # Follow transition zones across sleeves, waist, hips, fabric and joints.
                mixed=(w[:,1]>.015)
                risk=np.flatnonzero(mixed[f].any(1))
                if not len(risk):continue
                count=550 if node['name']=='Surface' else 92
                sub=f[risk[np.linspace(0,len(risk)-1,min(len(risk),count),dtype=int)]]
                vec=x[sub[:,1:]]-x[sub[:,0:1]]
                length=np.linalg.norm(vec,axis=2)
                norm=np.cross(vec[:,0],vec[:,1])
                area=np.linalg.norm(norm,axis=1)
                good=(area>length.prod(1)*.17)&(length.min(1)>.00035)
                sub=sub[good]
                if not len(sub):continue
                idx=sub.ravel()
                mat=np.zeros((len(idx),self.n,4),dtype='f')
                hom=np.column_stack((x[idx],np.ones(len(idx))))
                for k in range(4):
                    mat[np.arange(len(idx)),ids[idx,k]]+=w[idx,k,None]*hom
                samples.append((mat.reshape(len(idx),-1),norm[good],ids[sub[:,0],0],length[good]))
        if not samples:raise ValueError('Não há articulações com pesos graduais.')
        self.matrix,self.norm,self.owner,self.length=map(np.concatenate,zip(*samples))
        self.norm2=np.maximum(np.sum(self.norm**2,axis=1),1e-12)
        self.rest=np.array([p for _,p in bones.values()])
        self.contacts=[]
        # Capsules around torso/head, separate clearance for hands and forearms.
        for side in ('Left','Right'):
            for key in ('Hand','ForeArm'):
                for a,b,r in [('Spine','Spine2',.49),('Head','Neck',.30)]:
                    names=[a,b,side+key,'LeftArm','RightArm']
                    if not all(n in bones for n in names):continue
                    i,j,k,l,m=[self.names.index(n) for n in names]
                    width=np.linalg.norm(self.rest[l]-self.rest[m])
                    initial=segment_clearance(self.rest[[i]],self.rest[[j]],self.rest[[k]])[0]
                    self.contacts.append((i,j,k,min(initial*.84,width*r)))
        self.pos={name:i for i,name in enumerate(self.names)}

    def evaluate(self,q,root):
        count=len(root)
        rotations=np.empty((self.n,count,3,3),dtype='f')
        positions=np.empty((self.n,count,3),dtype='f')
        for i,(name,(parent,point)) in enumerate(self.bones.items()):
            local=q[name].as_matrix() if name in q else np.eye(3)
            if parent:
                j=self.pos[parent]
                positions[i]=positions[j]+rotations[j]@(point-self.rest[j])
                rotations[i]=rotations[j]@local
            else:
                positions[i]=root
                rotations[i]=local
        clearance=np.full(count,np.inf)
        for i,j,k,r in self.contacts:
            gap=segment_clearance(positions[i],positions[j],positions[k])-r
            clearance=np.minimum(clearance,gap)
        # Batched linear blend skinning with exactly the exported weights.
        offset=positions-np.einsum('ntij,nj->nti',rotations,self.rest)
        transform=np.concatenate((rotations,offset[...,None]),axis=3).astype('f')
        posed=self.matrix@transform.transpose(0,3,1,2).reshape(self.n*4,-1)
        tri=posed.reshape(-1,3,count,3)
        edges=tri[:,1:]-tri[:,:1]
        normals=np.cross(edges[:,0],edges[:,1])
        expected=np.einsum('ntij,nj->nti',rotations[self.owner],self.norm)
        orient=np.einsum('nti,nti->nt',normals,expected)/self.norm2[:,None]
        ratio=np.linalg.norm(edges,axis=-1)/self.length[:,:,None]
        bad=(ratio>1.85).any(1)|(ratio<.42).any(1)|(orient<.05)
        self.hotspots={self.names[i]:int(bad[self.owner==i].sum()) for i in np.unique(self.owner[bad.any(1)])}
        if not np.isfinite(ratio).all():raise ValueError('Movimento não finito.')
        return dict(fold_samples=int((orient<.05).sum()),strain_samples=int(bad.sum()),regions=self.hotspots,
                    contact_frames=int((clearance<-.004).sum()),peak_stretch=round(float(ratio.max()),3))

    def correct(self,name,times,q,root):
        before=self.evaluate(q,root)
        def risk(m):
            return (m['contact_frames']*10+m['fold_samples']*4+m['strain_samples'])
        chosen=q
        after=before
        gain=1.
        if risk(before):
            # Preserve unaffected limbs. Lower the gain only on chains implicated
            # by contact, folding, or strain, and retest the complete clip.
            filtered={joint:R.from_quat(gaussian_filter1d(continuous(rot),.68,axis=0,mode='nearest')).as_rotvec()
                      for joint,rot in q.items() if joint!='Hips'}
            gains={joint:1. for joint in filtered}
            for strength in (.84,.66,.48,.32,.23,.16):
                candidate={}
                zones=set(after['regions'])
                legs=any(j.endswith(('Leg','Foot','ToeBase')) for j in zones)
                spine=any(j.startswith(('Hips','Spine','Neck','Head')) for j in zones)
                arms=after['contact_frames'] or any(j.endswith(('Arm','Hand','Shoulder')) for j in zones)
                if strength<=.23 and risk(after):
                    arms=legs=spine=True
                for joint,rot in q.items():
                    if joint=='Hips':
                        candidate[joint]=rot
                        continue
                    # Smooth in the hemisphere of the preceding key. Use one envelope
                    # per clip to avoid pumping or abrupt pops from per-frame clamps.
                    if joint.endswith(('Leg','Foot','ToeBase')):
                        affected=legs or 'Hips' in zones
                    elif joint.endswith(('Arm','Hand','Shoulder')):
                        affected=arms or spine
                    else:
                        affected=spine or arms
                    if affected:gains[joint]=strength
                    candidate[joint]=R.from_rotvec(filtered[joint]*gains[joint]) if gains[joint]<1 else rot
                m=self.evaluate(candidate,root)
                if risk(m)<risk(after):
                    gain,after,chosen=strength,m,candidate
                if not risk(after):break
        self.info[name]=dict(before=before,after=after,strength=gain,review=bool(risk(after)),frames=len(times),
                             reduced_range=gain<.32)
        return chosen

    def report(self):
        return dict(sampled_faces=len(self.owner),frames=sum(a['frames'] for a in self.info.values()),
                    corrected=[n for n,v in self.info.items() if v['strength']<1],
                    review=[n for n,v in self.info.items() if v['review']],clips=self.info)

