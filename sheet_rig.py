# Python 3.12 | sheet_rig.py | Forge3D | glTF skins and local motion retargeting
from pathlib import Path
import json
import struct
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation as R

MOTIONS=Path(__file__).parent/'vendor'/'kinemiq'/'GLB'/'GLB'
IDENTITY=[0.,0.,0.,1.]

class Binary:
    def __init__(self,data):
        if data[:4]!=b'glTF':raise ValueError('GLB inválido')
        end=20+struct.unpack_from('<I',data,12)[0]
        self.doc=json.loads(data[20:end])
        self.bin=bytearray(data[end+8:])

    def read(self,index):
        info=self.doc['accessors'][index]
        view=self.doc['bufferViews'][info['bufferView']]
        width={'VEC4':4,'VEC3':3,'VEC2':2,'SCALAR':1,'MAT4':16}[info['type']]
        dtype={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[info['componentType']]
        offset=view.get('byteOffset',0)+info.get('byteOffset',0)
        return np.frombuffer(self.bin,dtype,count=info['count']*width,offset=offset).reshape(-1,width).copy()

    def add(self,array,kind,target=None,byte=False):
        indices=target==34963
        data=np.ascontiguousarray(array,dtype='<u4' if indices else ('u1' if byte else '<f4'))
        if not np.isfinite(data).all():raise ValueError('Animação com valores inválidos')
        self.bin.extend(bytes(-len(self.bin)%4))
        view=dict(buffer=0,byteOffset=len(self.bin),byteLength=data.nbytes)
        if target:view['target']=target
        info=dict(bufferView=len(self.doc['bufferViews']),count=len(data),type=kind,componentType=5121 if byte else 5126)
        if indices:info.update(componentType=5125,min=[int(data.min())],max=[int(data.max())])
        elif kind=='SCALAR':info.update(min=[float(data.min())],max=[float(data.max())])
        self.doc['bufferViews'].append(view)
        self.doc['accessors'].append(info)
        self.bin.extend(data.tobytes())
        return len(self.doc['accessors'])-1

    def bytes(self):
        self.bin.extend(bytes(-len(self.bin)%4))
        self.doc['buffers'][0]['byteLength']=len(self.bin)
        doc=json.dumps(self.doc,separators=(',',':'),allow_nan=False).encode()
        doc+=b' '*(-len(doc)%4)
        return (struct.pack('<4sIII4s',b'glTF',2,len(doc)+len(self.bin)+28,len(doc),b'JSON')
                +doc+struct.pack('<I4s',len(self.bin),b'BIN\0')+self.bin)

@lru_cache(maxsize=38)
def motion(file):
    glb=Binary(file.read_bytes())
    nodes=glb.doc['nodes']
    anim=glb.doc['animations'][0]
    by_target={}
    times=None
    for track in anim['channels']:
        channel=track['target']
        sampler=anim['samplers'][track['sampler']]
        clock=glb.read(sampler['input']).ravel()
        if times is None:times=clock
        if not np.array_equal(clock,times):raise ValueError('Tempos de animação incompatíveis')
        by_target[channel['node'],channel['path']]=glb.read(sampler['output'])
    pos={}
    def visit(i,q,p):
        node=nodes[i]
        tr=np.array(by_target.get((i,'translation'),node.get('translation',[0,0,0])))
        p=p+q.apply(tr)
        pos[node['name']]=p
        child_q=q*R.from_quat(by_target.get((i,'rotation'),node.get('rotation',IDENTITY)))
        for k in node.get('children',[]):visit(k,child_q,p)
    visit(glb.doc['scenes'][0]['nodes'][0],R.identity(len(times)),np.zeros((len(times),3)))
    return times,pos

def layout(pose):
    combat=pose=='combat'
    table={}
    def joint(name,parent,xyz):
        table[name]=(parent,(np.array(xyz)-[530,2748,0])*[.001,-.001,.001])
    joint('Hips',None,(530,1880,-20) if combat else (530,1720,0))
    joint('Spine','Hips',(530,1780,0) if combat else (530,1570,0))
    joint('Spine1','Spine',(530,1650,36) if combat else (530,1420,0))
    joint('Spine2','Spine1',(530,1550,57) if combat else (530,1290,0))
    joint('Neck','Spine2',(530,1485,90) if combat else (530,1200,0))
    joint('Head','Neck',(530,1420,128) if combat else (530,1100,0))
    for sign,label in [(1,'Left'),(-1,'Right')]:
        right=sign<0
        raised=pose=='model' and right
        if combat:
            arm=[(381,1535,57),(390,1705,161),(516,1852,318)] if right else [(659,1548,49),(725,1730,115),(629,1902,267)]
            leg=[(409,1920,0),(297,2230,108),(190,2581,168)] if right else [(653,1920,0),(775,2100,0),(789,2494,-249)]
        else:
            arm=[(364,1280,0),(232,1452,105),(249,1278,0)] if raised else [
                (530+sign*166,1280,0),(530+sign*218,1520,0),(253 if right else 773,1803,29)]
            leg=[(530+sign*101,1760,0),(530+sign*153,2203,27),(352 if right else 760,2600,31)]
        joint(label+'Shoulder','Spine2',(530+sign*82,arm[0][1],arm[0][2]))
        joint(label+'Arm',label+'Shoulder',arm[0])
        joint(label+'ForeArm',label+'Arm',arm[1])
        joint(label+'Hand',label+'ForeArm',arm[2])
        joint(label+'UpLeg','Hips',leg[0])
        joint(label+'Leg',label+'UpLeg',leg[1])
        joint(label+'Foot',label+'Leg',leg[2])
        joint(label+'ToeBase',label+'Foot',np.array(leg[2])+[sign*41,61,126])
    return table

def skin(name,points,pose,bones):
    x,y,z=(points*[1000,-1000,1000]+[530,2748,0]).T
    weights=np.zeros((len(x),len(bones)),np.float32)
    def put(b,w):weights[:,list(bones).index(b)]+=w
    def ease(a,b,v):
        u=np.clip((v-a)/(b-a),0,1)
        return u*u*(3-2*u)
    combat=pose=='combat'
    if name in ('Face','Hair'):put('Head',1)
    elif name=='Neck':
        f=ease(1215,1134,y-(321 if combat else 0))
        put('Head',f);put('Neck',1-f)
    elif name in ('Blade','Hilt','Bindings'):
        put('Spine2' if pose=='sling' else 'RightHand',1)
    elif name in ('Hand_R','Hand_L','Forearms'):
        for side in ['Right','Left']:
            q=(x<560 if side=='Right' else x>=560) if name=='Forearms' else float(name==('Hand_R' if side=='Right' else 'Hand_L'))
            f=ease(1740,1823,y)
            if combat:f=ease(1770,1850,y)
            if pose=='model' and side=='Right':f=ease(1317,1265,y)
            put(side+'ForeArm',q*(1-f));put(side+'Hand',q*f)
    elif name=='Sleeves':
        for side in ['Right','Left']:
            q=x<530 if side=='Right' else x>=530
            h=y-(245 if combat else 0)
            a=ease(1210,1345,h)
            f=ease(1420,1590,h) if pose!='model' or side!='Right' else ease(1390,1460,h)*.36
            put('Spine2',q*(1-a));put(side+'Arm',q*a*(1-f));put(side+'ForeArm',q*a*f)
    elif name in ('Tabi','Hakama','Haori'):
        t=ease(1855 if combat else 1680,2100,y)
        put('Hips',1-t)
        for side in ['Right','Left']:
            q=ease(438,623,x) if name=='Tabi' else ease(250,810,x)
            if side=='Right':q=1-q
            if name=='Tabi':put(side+'Foot',q*t);continue
            k=ease(2100,2420,y)
            put(side+'UpLeg',q*t*(1-k));put(side+'Leg',q*t*k)
    elif name=='Obi':put('Hips',.7);put('Spine',.3)
    else:
        h=y-(224 if combat else 0)
        f=ease(1290,1430,h);g=ease(1430,1580,h);j=ease(1580,1700,h)
        put('Spine2',1-f);put('Spine1',f-g);put('Spine',g-j);put('Hips',j)
    ids=np.argsort(-weights,axis=1,kind='stable')[:,:4]
    w=np.take_along_axis(weights,ids,axis=1)
    if np.min(w.sum(1))<.99:raise ValueError('Pesos incompletos em '+name)
    ids[w==0]=0
    return ids,w/w.sum(1,keepdims=True)

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)

def frame(x,y):
    z=unit(np.cross(x,y))
    return R.from_matrix(np.stack((unit(x),unit(np.cross(z,x)),z),axis=-1))

def attenuate(q,amount,limit=3.14):
    vectors=q.as_rotvec()
    return R.from_rotvec(vectors*np.minimum(amount,limit/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-7)))

def swing(u,v):
    a=unit(u);b=unit(v)
    quat=np.column_stack((np.cross(a,b),1+np.sum(a*b,axis=1)))
    opposite=np.linalg.norm(quat,axis=1)<1e-6
    if opposite.any():
        direction=a[opposite]
        axis=np.eye(3)[np.argmin(abs(direction),axis=1)]
        quat[opposite,:3]=unit(np.cross(direction,axis))
        quat[opposite,3]=0
    return R.from_quat(quat)

def ground(bones,q,root,feet,air):
    # Use vertices from the exported shoes, not the ankle joints, as contacts.
    floor=min(v[:,1].min() for v in feet.values())
    low=np.full(len(root),np.inf)
    for side,sole in feet.items():
        xyz=root.copy()
        parent='Hips'
        rotation=q[parent]
        for joint in ('UpLeg','Leg','Foot'):
            name=side+joint
            xyz+=rotation.apply(bones[name][1]-bones[parent][1])
            rotation=rotation*q[name]
            parent=name
        heights=rotation.as_matrix()[:,1,:]@(sole-bones[parent][1]).T
        low=np.minimum(low,xyz[:,1]+heights.min(axis=1))
    correction=floor+air-low
    if not np.isfinite(correction).all():raise ValueError('Posição dos pés inválida.')
    root[:,1]+=correction
    return float(np.max(np.abs(correction)))

def planted_stance(times,bones,q,crouch):
    """Fit a two-link leg to each grounded ankle in a stationary stance."""
    phase=np.sin(times*(2*np.pi/max(.001,times[-1])))
    pulse=np.cos(times*(2*np.pi/max(.001,times[-1])))
    n=len(times)
    hip=bones['Hips'][1]
    height=min(hip[1]-bones[s+'Foot'][1][1] for s in ('Left','Right'))
    if height<.23:return None
    drop=height*((.20 if crouch else .064)+.009*phase)
    distance=height*(.216 if crouch else .068)
    lean=(.24 if crouch else .055)+.012*phase
    root=hip+np.column_stack((pulse*.006,-drop,phase*.008-distance))
    q['Hips']=R.from_euler('x',lean[:,None]*.38)
    for name in ('Spine','Spine1','Spine2'):
        q[name]=R.from_euler('x',lean[:,None]*(.62/3))
    q['Neck']=R.from_euler('x',-lean[:,None]*.63)
    q['Head']=R.from_euler('x',-lean[:,None]*.28)
    for label,sign in [('Left',1),('Right',-1)]:
        thigh,knee,foot=(bones[label+suffix][1] for suffix in ('UpLeg','Leg','Foot'))
        u,v=knee-thigh,foot-knee
        a,b=np.linalg.norm(u),np.linalg.norm(v)
        if min(a,b)<.05:return None
        origin=root+q['Hips'].apply(thigh-hip)
        target=foot+np.array([sign*height*(.077 if crouch else .095),0,sign*height*(.026 if crouch else .12)])
        ray=target-origin
        length=np.clip(np.linalg.norm(ray,axis=1),abs(a-b)+1e-5,a+b-1e-5)
        axis=unit(ray)
        pole=np.array([sign*(.29 if crouch else .22),0,1.])
        bend=unit(pole-(axis@pole)[:,None]*axis)
        along=(a*a-b*b+length**2)/(2*length)
        first=axis*along[:,None]+bend*np.sqrt(np.maximum(0,a*a-along**2))[:,None]
        upper=swing(np.tile(u,(n,1)),first)
        lower=swing(np.tile(v,(n,1)),ray-first)
        q[label+'UpLeg']=q['Hips'].inv()*upper
        q[label+'Leg']=upper.inv()*lower
        q[label+'Foot']=lower.inv()
        # Keep the hands clear of the knees and raise the forearms for guard.
        q[label+'Arm']=R.from_euler('xz',np.column_stack(((-.47 if crouch else -.31)+.026*phase,np.full(n,sign*(.102 if crouch else .02)))))
        q[label+'ForeArm']=R.from_euler('xz',np.column_stack(((-.58 if crouch else -1.48)+.036*pulse,np.full(n,-sign*(.22 if crouch else .53)))))
    return root


def transfer(file,pose,bones,feet,checks):
    times,p=motion(file)
    count=len(times)
    combat=pose=='combat'
    q={}
    trunk=p['neck_01']-p['pelvis']
    hips=frame(p['thigh_l']-p['thigh_r'],trunk)
    chest=frame(p['upperarm_l']-p['upperarm_r'],trunk)
    q['Hips']=attenuate(hips,.82,1.1)
    spine=attenuate(hips.inv()*chest,.30,.48)
    for name in ('Spine','Spine1','Spine2'):q[name]=spine
    upper=q['Hips']*spine*spine*spine
    q['Neck']=attenuate(swing(np.tile([0.,1.,0.],(count,1)),upper.inv().apply(p['Head']-p['neck_01'])),.6,.42)
    q['Head']=attenuate(upper.inv(),.24,.28)
    for s,label in [('l','Left'),('r','Right')]:
        raised=pose=='model' and s=='r'
        for group,root,chain in [('arm',upper,[('Arm','upperarm','lowerarm'),('ForeArm','lowerarm','hand')]),
                                ('leg',q['Hips'],[('UpLeg','thigh','calf'),('Leg','calf','foot')])]:
            if group=='leg' and pose=='bust':continue
            parent=root
            for bone,start,end in chain:
                key=label+bone
                target=parent.inv().apply(p[end+'_'+s]-p[start+'_'+s])
                if pose in ('humanoid','bust'):
                    child={'Arm':'ForeArm','ForeArm':'Hand','UpLeg':'Leg','Leg':'Foot'}[bone]
                    rest=bones[label+child][1]-bones[key][1]
                    direction=np.tile(rest,(count,1))
                    if group=='arm' and bone=='Arm':
                        target=unit(target)
                        sign=1 if s=='l' else -1
                        target[:,0]=sign*np.maximum(.10,sign*target[:,0])
                    amount=.72 if group=='leg' else .73
                    limit=.89 if group=='leg' else 1.16
                elif combat or (raised and group=='arm'):
                    # Preserve both-hand constraints and the raised sword grip.
                    direction=np.broadcast_to(target[0],target.shape)
                    amount=.20 if combat else .42
                    limit=.17 if combat else .40
                else:
                    direction=np.tile([.17 if s=='l' else -.17,-1.,0.],(count,1))
                    amount=.72 if group=='leg' else .78
                    limit=.77 if group=='leg' else 1.34
                q[key]=attenuate(swing(direction,target),amount,limit)
                if combat and group=='arm':q[key]=R.identity(count)
                parent=parent*q[key]
            if group=='leg':
                q[label+'Foot']=attenuate(parent.inv(),.8,.65)
    if 'sword' in file.stem.lower() and pose=='model':
        # Wrist orientation follows the attacking forearm, while the hilt stays locked.
        v=upper.inv().apply(p['hand_r']-p['lowerarm_r'])
        q['RightHand']=attenuate(swing(np.broadcast_to(v[0],v.shape),v),.46,.76)
    displacement=p['pelvis']-p['pelvis'][0]
    displacement[:,[0,2]]-=np.linspace(0,1,count)[:,None]*displacement[-1,[0,2]]
    displacement=np.clip(displacement,[-.12,-.24,-.12],[.12,.46,.12])
    root=bones['Hips'][1]+displacement*(.38 if combat else .84)
    if pose=='bust':root[:]=bones['Hips'][1]
    if pose=='humanoid' and file.stem in ('Idle_crouching','Idle_with_a_sword'):
        pose_q=dict(q)
        adjusted=planted_stance(times,bones,pose_q,file.stem=='Idle_crouching')
        if adjusted is not None:
            q,root=pose_q,adjusted
            if feet:checks[file.stem]=round(ground(bones,q,root,feet,np.zeros(count)),4)
            return times,q,root
    if feet and file.stem.startswith(('Idle_','Walk_','Run_','Sword_','Block_','Action_','Punch_','Jump_')):
        air=np.clip(np.minimum(p['foot_l'][:,1],p['foot_r'][:,1])-.105,0,.32)
        if file.stem=='Jump_in_the_air':
            air=.30*np.sin(np.pi*times/times[-1])**2
        checks[file.stem]=round(ground(bones,q,root,feet,air*(.45 if combat else .85)),4)
    return times,q,root

def attach(data,pose,bones=None,custom_skin=None):
    glb=Binary(data)
    doc=glb.doc
    if bones is None:bones=layout(pose)
    nodes=doc['nodes']
    index={}
    matrices=[]
    for key,(parent,p) in bones.items():
        index[key]=len(nodes)
        offset=p-bones[parent][1] if parent else p
        nodes.append(dict(name='mixamorig'+key,translation=offset.tolist()))
        if parent:nodes[index[parent]].setdefault('children',[]).append(index[key])
        inv=np.eye(4);inv[:3,3]=-p
        matrices.append(inv.T.reshape(16))
    doc['scenes'][0]['nodes'].append(index['Hips'])
    doc['skins']=[dict(name='Forge3D Humanoid',joints=list(index.values()),skeleton=index['Hips'],
                       inverseBindMatrices=glb.add(matrices,'MAT4'))]
    feet={}
    checks={}
    for node in nodes:
        if 'mesh' not in node:continue
        node['skin']=0
        for prim in doc['meshes'][node['mesh']]['primitives']:
            attrs=prim['attributes']
            points=glb.read(attrs['POSITION'])
            if node['name']=='Tabi':
                for side,mask in [('Right',points[:,0]<0),('Left',points[:,0]>=0)]:
                    feet[side]=points[mask]
            if pose=='humanoid':
                for side in ('Right','Left'):
                    foot=bones[side+'Foot'][1]
                    distances=np.linalg.norm(points[:,:2]-foot[:2],axis=1)
                    near=points[distances<.29]
                    if not len(near):near=points[np.argsort(distances)[:750]]
                    feet[side]=near[np.argsort(near[:,1])[:750:4]]
            ids,w=custom_skin if custom_skin is not None else skin(node['name'],points,pose,bones)
            attrs['JOINTS_0']=glb.add(ids,'VEC4',34962,True)
            attrs['WEIGHTS_0']=glb.add(w,'VEC4',34962)
    doc['animations']=[]
    from motion_guard import Guard
    guard=Guard(glb,bones)
    def clip(name,times,rotation,position=None):
        rest=np.tile(bones['Hips'][1],(len(times),1))
        rotation=guard.correct(name,times,rotation,position if position is not None else rest)
        if position is not None and feet and name in checks and guard.info[name]['strength']<1:
            _,p=motion(MOTIONS/(name+'.glb'))
            air=np.clip(np.minimum(p['foot_l'][:,1],p['foot_r'][:,1])-.105,0,.32)
            if name=='Jump_in_the_air':air=.30*np.sin(np.pi*times/times[-1])**2
            if pose=='humanoid' and name in ('Idle_crouching','Idle_with_a_sword'):air[:]=0
            ground(bones,rotation,position,feet,air*(.45 if pose=='combat' else .85))
        item=dict(name=name,channels=[],samplers=[])
        clock=glb.add(times,'SCALAR')
        def channel(bone,target,values,kind):
            item['channels'].append(dict(sampler=len(item['samplers']),target=dict(node=index[bone],path=target)))
            item['samplers'].append(dict(input=clock,output=glb.add(values,kind),interpolation='LINEAR'))
        for bone,rot in rotation.items():
            quat=rot.as_quat()
            dots=np.sum(quat[:-1]*quat[1:],axis=1)
            quat[1:]*=np.cumprod(np.where(dots<0,-1.,1.))[:,None]
            channel(bone,'rotation',quat,'VEC4')
        if position is not None:channel('Hips','translation',position,'VEC3')
        doc['animations'].append(item)
    time=np.linspace(0,3.6,61)
    breath=np.sin(time*2*np.pi/3.6)
    clip('Respirar',time,{'Spine1':R.from_euler('x',breath[:,None]*.023),
                          'Neck' if 'Neck' in bones else 'Head':R.from_euler('x',-breath[:,None]*.018)})
    if pose=='adaptive':
        for name,length,bend,lift,cycles in [('Flutuar',3.2,.07,.12,1),('Ondular',2.1,.19,.04,2),
                                             ('Jump_in_the_air',1.4,.08,.34,1),('Action_dance',2.4,.17,.085,3),
                                             ('Girar',4.,0.,.025,1)]:
            clock=np.linspace(0,length,97)
            phase=clock*2*np.pi*cycles/length
            joints={k:R.from_euler('z',(bend*np.sin(phase-i*.78))[:,None])
                    for i,k in enumerate(bones) if k!='Hips'}
            if name=='Girar':joints['Hips']=R.from_euler('y',phase[:,None])
            position=bones['Hips'][1]+np.column_stack((phase*0,lift*(1-np.cos(phase))*.5,phase*0))
            clip(name,clock,joints,position)
        doc['asset']['extras']=dict(source='Forge3D',pose=pose)
        return glb.bytes(),dict(joints=len(bones),clips=[c['name'] for c in doc['animations']],guard=guard.report())
    for file in sorted(MOTIONS.glob('*.glb')):
        if pose=='bust' and not file.stem.startswith(('Idle_arms','Idle_talk','Idle_relax','Idle_with','Punch_',
                                                       'Hit_to','Sword_','Block_','Action_dance','Action_interact')):continue
        clip(file.stem,*transfer(file,pose,bones,feet,checks))
    if len(doc['animations'])<(10 if pose=='bust' else 36):raise ValueError('Pacote de movimentos incompleto.')
    doc['asset']['extras']=dict(source='Quaternius / KinemIQ CC0',pose=pose)
    return glb.bytes(),dict(joints=len(bones),clips=[c['name'] for c in doc['animations']],
                            max_ground_correction_m=checks,guard=guard.report())

