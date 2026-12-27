# Python 3.12 | character_volume.py | closed textured surface and image-driven rig
from io import BytesIO
from pathlib import Path
import gc
import numpy as np
from PIL import Image,ImageFilter
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes
from character_fit import extract,fit,depth_map,resize
from sheet_rig import Binary,attach
from sheet_repair import silhouette_checks


def adjacency(faces,n):
    a=faces.ravel()
    b=faces[:,[1,2,0]].ravel()
    matrix=coo_matrix((np.ones(len(a),dtype='f'),(a,b)),shape=(n,n)).tocsr()
    if (matrix-matrix.T).nnz or matrix.data.max()!=1:
        raise ValueError('A malha contém bordas abertas ou faces sobrepostas.')
    return matrix.multiply(1/np.maximum(1,np.asarray(matrix.sum(axis=1)))).tocsr()


def volume(image,mask,report,bones,views=None):
    # A continuous signed field. Each column intersects the shell once at the
    # front and once at the back, with an elliptical transition at the contour.
    resolution=384 if views else 320
    size=tuple(max(10,round(resolution*v/max(image.size))) for v in image.size)
    depth=depth_map(image,mask,size)
    contour=nd.gaussian_filter(resize(mask,size),.63)>.49
    label,_=nd.label(contour)
    contour=label==(np.argmax(np.bincount(label.ravel())[1:])+1)
    if not contour.any():raise ValueError('Contorno insuficiente para reconstrução.')
    contours=np.pad(contour,3)
    depth=np.pad(depth,3,mode='edge')
    dist=nd.distance_transform_edt(contours).astype('f')
    smooth=nd.gaussian_filter(dist,2)
    radius=nd.maximum_filter(smooth,21)
    radius=np.minimum(45,np.maximum(dist,nd.gaussian_filter(radius,3)))
    z0=nd.gaussian_filter(depth*contours,5)/np.maximum(.001,nd.gaussian_filter(contours.astype('f'),5))
    center=(z0-.5)*15
    relief=(depth-z0)*16
    half=np.sqrt(np.maximum(0,dist*(2*radius-dist)))*.76
    half=np.where(dist>radius,.76*radius,half)
    if bones:
        from character_anatomy import anatomical_field
        center,half,relief=anatomical_field(bones,size,dist,center,half,relief,report)
    half=nd.gaussian_filter(half,.85)*contours
    front=center+np.maximum(2.,half+relief*np.minimum(1,dist/8))
    back=center-np.maximum(2.,half*.91)
    if bones:
        from character_anatomy import sculpt_profile
        sculpt_profile(bones,size,dist,front,back,report)
        center=(front+back)*.5
    if views:
        from character_views import fit_depth
        fit_depth(views,contours,front,back)
        center=(front+back)*.5
    span=np.arange(np.floor(back.min())-2,np.ceil(front.max())+3,dtype='f')
    plane=.5-(~contours).astype('f')
    field=np.empty((len(span),*dist.shape),dtype='f')
    for i,z in enumerate(span):
        field[i]=np.minimum(np.minimum(front-z,z-back),plane*2)
    field=nd.gaussian_filter(field,(.63,.49,.49))
    pts,faces,_,_=marching_cubes(field,.012,allow_degenerate=False)
    del field
    pts=pts[:,[2,1,0]].copy()
    pts[:,2]+=span[0]
    n=len(pts)
    faces=faces.copy().astype('i')
    avg=adjacency(faces,n)
    # Positive and negative Laplacian passes reduce stair steps without shrinking the contour.
    for _ in range(5):
        pts+=.48*(avg@pts-pts)
        pts-=.49*(avg@pts-pts)
    extent=np.array(size,dtype='f')
    uv=(pts[:,:2]-2.5)/extent
    side=pts[:,2]-nd.map_coordinates(center,pts[:,[1,0]].T,order=1,mode='nearest')
    xyz=pts.copy()
    xyz[:,0]-=size[0]*.5+2.5
    xyz[:,1]=size[1]+2.5-pts[:,1]
    xyz*=1.8/max(size)
    abc=xyz[faces]
    normals=np.cross(abc[:,1]-abc[:,0],abc[:,2]-abc[:,0])
    if np.sum(abc[:,0]*normals)<0:
        faces=faces[:,::-1].copy()
        normals*=-1
    if not np.isfinite(xyz).all() or np.min(np.linalg.norm(normals,axis=1))<1e-12:
        raise ValueError('A superfície perdeu volume. Confira a silhueta.')
    normal=np.zeros_like(xyz)
    for j in range(3):np.add.at(normal,faces[:,j],normals)
    normal/=np.maximum(1e-12,np.linalg.norm(normal,axis=1,keepdims=True))
    for _ in range(6 if views else 4):
        normal=.34*normal+.66*(avg@normal)
        normal/=np.maximum(1e-12,np.linalg.norm(normal,axis=1,keepdims=True))
    report.update(watertight=True,nonmanifold_edges=0,depth='Depth Anything V2 Small',
                  vertices=n,faces=len(faces),dimensions_m=np.ptp(xyz,axis=0).round(5).tolist())
    return xyz,faces,normal,uv,side,avg


def texture(image,mask,out,bones,report,views=None):
    # Inpaint the gutter from the nearest subject color, including enclosed holes.
    scale=min(1,1400/max(image.size))
    size=tuple(max(1,round(k*scale)) for k in image.size)
    mask=resize(mask,size)>.5
    rgb=np.asarray(image.resize(size,Image.Resampling.LANCZOS)).copy()
    idx=nd.distance_transform_edt(~mask,return_distances=False,return_indices=True)
    rgb[~mask]=rgb[idx[0][~mask],idx[1][~mask]]
    from character_anatomy import material_views
    front,back=material_views(rgb,mask,bones,report)
    if views:
        from character_views import align_back,color_gutter
        back=align_back(views,mask).resize(front.size,Image.Resampling.LANCZOS)
        profile=Image.fromarray(color_gutter(views['side'],views['profile']))
    if max(size)<=720:
        from sheet_detail import upscale
        front=Image.fromarray(upscale(np.asarray(front)))
        back=back.resize(front.size,Image.Resampling.LANCZOS)
    front=front.filter(ImageFilter.UnsharpMask(radius=1.5,percent=48,threshold=5))
    atlas=Image.new('RGB',((3*front.width+32 if views else 2*front.width+16),front.height))
    if views:
        profile=profile.resize(front.size,Image.Resampling.LANCZOS)
        atlas.paste(profile,(2*front.width+32,0))
        atlas.paste(back.crop((back.width-1,0,back.width,back.height)).resize((8,front.height)),(2*front.width+16,0))
        atlas.paste(profile.crop((0,0,1,front.height)).resize((8,front.height)),(2*front.width+24,0))
    atlas.paste(front);atlas.paste(back,(front.width+16,0))
    atlas.paste(front.crop((front.width-1,0,front.width,front.height)).resize((8,front.height)),(front.width,0))
    atlas.paste(back.crop((0,0,1,front.height)).resize((8,front.height)),(front.width+8,0))
    original=Image.new('RGB',size,'white')
    original.paste(image.resize(size),mask=Image.fromarray(mask))
    original.save(out/'reference.png')
    data=BytesIO();atlas.save(data,format='PNG')
    return data.getvalue(),atlas.size


def weights(xyz,bones,avg,report,cuts=(),size=None,mask=None):
    names=list(bones)
    weights=np.zeros((len(xyz),len(names)),dtype='f')
    if report['anatomy']=='adaptive':
        dims=np.ptp(xyz,axis=0)
        axis=int(dims[1]>dims[0])
        u=(xyz[:,axis]-xyz[:,axis].min())/dims[axis]
        weights[:]=np.exp(-((u[:,None]-np.linspace(0,1,len(names)))/.235)**2)
    else:
        # Seed weights by distances to the actual fitted bone segments.
        # Smoothing follows triangle adjacency and cannot jump an open sleeve gap.
        for j,name in enumerate(names):
            start=bones[name][1]
            targets=[pos for parent,pos in bones.values() if parent==name]
            if name=='Head':targets=[start+[0,.18,0]]
            if not targets:targets=[start]
            for end in targets:
                axis=end-start
                d=xyz-start
                d[:,2]*=.28
                t=np.clip((d@axis)/max(1e-9,axis@axis),0,1)
                dist2=np.sum((d-t[:,None]*axis)**2,axis=1)
                strength=1. if name not in ('LeftShoulder','RightShoulder') else .42
                weights[:,j]=np.maximum(weights[:,j],strength/(dist2+.004)**2.3)
        if report['anatomy']=='humanoid':
            # Keep a continuous garment between the legs a little more stable than the feet.
            hip=bones['Hips'][1]
            drop=hip[1]-xyz[:,1]
            waist=np.clip((drop+.13)/.22,0,1)*np.clip((.24-drop)/.15,0,1)
            mid=np.exp(-((xyz[:,0]-hip[0])/.125)**2)*waist
            weights[:,names.index('Hips')]+=weights.max(1)*mid*.68
            # Prevent influence from the other foot or hand crossing a gap.
            for j,name in enumerate(names):
                if name.endswith(('Leg','Foot','ToeBase')):
                    across=(hip[0]-xyz[:,0])*(1 if name.startswith('Left') else -1)
                    weights[:,j]*=1-np.clip(across/.09+.5,0,1)*np.clip((drop-.06)/.21,0,1)
                if name.endswith(('Arm','Hand')):
                    wrist=bones[name[:4 if name.startswith('Left') else 5]+'Hand'][1]
                    weights[:,j]*=np.clip((xyz[:,1]-wrist[1]+.22)/.11,0,1)
    if cuts:
        from character_seams import isolate
        isolate(weights,xyz,names,cuts,size)
    if report.get('views') and report['anatomy']=='humanoid':
        # Split left and right sleeves using actual background runs instead
        # of proximity to the waist, especially for loose clothing.
        for side,sign in [('Left',1),('Right',-1)]:
            arm=bones[side+'Arm'][1];elbow=bones[side+'ForeArm'][1]
            wrist=bones[side+'Hand'][1]
            u=sign*(xyz[:,0]-hip[0])
            arm_pos=np.interp(xyz[:,1],[wrist[1],elbow[1],arm[1]],[wrist[0],elbow[0],arm[0]])
            limit=sign*(arm_pos-hip[0])*.76
            beta=np.clip((u-limit)/.047+.5,0,1)*np.clip((xyz[:,1]-wrist[1]+.21)/.067,0,1)
            fade=np.clip((arm[1]+.07-xyz[:,1])/.16,0,1)
            for j,name in enumerate(names):
                is_arm=name.startswith(side) and name.endswith(('Shoulder','Arm','Hand'))
                weights[:,j]*=(1-fade*(1-beta)) if is_arm else (1-fade*beta)
        # Long garments need continuous weights across both thighs.
        drop=hip[1]-xyz[:,1]
        skirt=np.clip((drop-.01)/.16,0,1)*np.clip((.72-drop)/.16,0,1)
        influence=np.clip((xyz[:,0]-hip[0])/.49+.5,0,1)
        influence=influence**2*(3-2*influence)
        for bone in ('Leg','UpLeg'):
            l,r=names.index('Left'+bone),names.index('Right'+bone)
            total=weights[:,l]+weights[:,r]
            weights[:,l]=weights[:,l]*(1-skirt)+total*skirt*influence
            weights[:,r]=total-weights[:,l]
    if report['anatomy']=='humanoid' and mask is not None:
        from character_cloth import long_garment,cloth_weights
        if long_garment(mask):
            smooth=cloth_weights(xyz,bones,mask)
            if smooth is not None:
                weights=smooth
                report['garment']='divided_long'
    weights/=np.maximum(1e-12,weights.sum(1,keepdims=True))
    for _ in range(42):weights=.33*weights+.67*(avg@weights)
    if report['anatomy']=='humanoid':
        # Rigid cranium and soles, with smooth transitions over neck and ankle.
        def lock(name,alpha):
            alpha=np.clip(alpha,0,1)
            alpha=alpha*alpha*(3-2*alpha)
            weights[:]*=1-alpha[:,None]
            weights[:,names.index(name)]+=alpha
        neck=bones['Neck'][1];head=bones['Head'][1]
        span=np.linalg.norm(bones['LeftArm'][1]-bones['RightArm'][1])
        lock('Head',(xyz[:,1]-neck[1]+.07*span)/max(.065,head[1]-neck[1])*
             np.clip((.64*span-abs(xyz[:,0]-head[0]))/(.16*span),0,1))
        for side,sign in [('Left',1),('Right',-1)]:
            foot=bones[side+'Foot'][1]
            lock(side+'Foot',(foot[1]+.057-xyz[:,1])/.113*
                 np.clip(.5+sign*(xyz[:,0]-hip[0])/.12,0,1))
    ids=np.argsort(-weights,axis=1)[:,:4]
    w=np.take_along_axis(weights,ids,axis=1)
    # Make transitions continuous when the fourth and fifth influences exchange ranks.
    threshold=np.partition(weights,-5,axis=1)[:,-5,None]
    w=np.maximum(w-threshold,0)
    missing=w.sum(1)<1e-7
    w[missing,0]=1.
    w/=w.sum(1,keepdims=True)
    ids[w==0]=0
    return ids,w


def adaptive(xyz):
    axis=int(np.ptp(xyz[:,1])>np.ptp(xyz[:,0]))
    low,high=xyz[:,axis].min(),xyz[:,axis].max()
    table={}
    previous=None
    for t,name in zip(np.linspace(0,1,5),['Hips','Spine','Spine1','Spine2','Head']):
        marker=low+t*(high-low)
        center=xyz[abs(xyz[:,axis]-marker)<.12].mean(0).astype(float)
        center[axis]=marker
        table[name]=previous,center
        previous=name
    return table


def encode(xyz,faces,norm,uv,side,png,size,skin,views=None):
    # Split render vertices only on the UV seam. Copies carry identical skin weights.
    panel=(side[faces].mean(1)<0).astype(int)
    if views:
        from character_views import profile_uv
        side_u=profile_uv(views,xyz,uv)
        lateral=np.abs(norm[faces].mean(axis=1))
        # Side projection may show an arm over the torso. Never copy that
        # arm onto the garment, or a belt onto a wrist at the same height.
        sample=uv[faces].mean(1)
        width=(size[0]-32)//3
        atlas=np.asarray(Image.open(BytesIO(png)))
        u=np.clip(sample[:,0],0,1)
        v=(np.clip(sample[:,1],0,1)*(size[1]-1)).astype(int)
        ref=atlas[v,(u*(width-1)).astype(int)+panel*(width+16)].astype('f')
        alt=atlas[v,(side_u[faces].mean(1)*(width-1)).astype(int)+2*(width+16)].astype('f')
        error=np.linalg.norm(ref-alt,axis=1)
        valid=(error<30)&(lateral[:,0]>.74)&(lateral[:,2]<.48)
        valid|=(sample[:,1]<.148)&(lateral[:,0]>.57)
        panel[valid]=2
    mapping,new_faces=np.unique((faces+panel[:,None]*len(xyz)).ravel(),return_inverse=True)
    ix=mapping%len(xyz)
    coords=np.clip(uv[ix],0,1)
    width=(size[0]-32)//3 if views else (size[0]-16)//2
    channel=mapping//len(xyz)
    if views:coords[channel==2,0]=side_u[ix[channel==2]]
    coords[:,0]=(coords[:,0]*(width-1)+.5+channel*(width+16))/size[0]
    g=Binary.__new__(Binary);g.bin=bytearray()
    d=g.doc=dict(asset=dict(version='2.0',generator='Forge3D'),scene=0,scenes=[dict(nodes=[0])],
                 nodes=[dict(name='Surface',mesh=0)],bufferViews=[],accessors=[],buffers=[{}])
    position=g.add(xyz[ix],'VEC3',34962)
    d['accessors'][position].update(min=xyz.min(0).tolist(),max=xyz.max(0).tolist())
    # Retain only mild cavity darkening. Lighting is evaluated by the GLB
    # renderer from normals on the actual deformed surface.
    shade=np.clip(.94+.06*norm[ix,1],.85,1)
    attrs=dict(POSITION=position,NORMAL=g.add(norm[ix],'VEC3',34962),
               TEXCOORD_0=g.add(coords,'VEC2',34962),
               COLOR_0=g.add(np.repeat(shade[:,None],3,axis=1),'VEC3',34962))
    indices=g.add(new_faces,'SCALAR',34963)
    d['meshes']=[dict(name='Surface',primitives=[dict(attributes=attrs,indices=indices,material=0)])]
    d['materials']=[dict(name='Reference',pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),metallicFactor=0,roughnessFactor=.78))]
    d['images']=[dict(bufferView=len(d['bufferViews']),mimeType='image/png')]
    d['samplers']=[dict(wrapS=33071,wrapT=33071)]
    d['textures']=[dict(source=0,sampler=0)]
    d['bufferViews'].append(dict(buffer=0,byteOffset=len(g.bin),byteLength=len(png)))
    g.bin.extend(png)
    return g.bytes(),(skin[0][ix],skin[1][ix])


def generate(path,out,mode='auto',reference_manifest=None):
    # Explicit template path only. Auto must stay image-driven for fidelity.
    # (The registered swordsman template is a fixed character layout and breaks
    # fidelity for arbitrary uploaded sheets/characters.)
    if mode in ('swordsman_template','sheet_swordsman'):
        from sheet_model import load_rgb,analyse,generate as registered
        source=load_rgb(path)
        match,single=analyse(source)
        if match and match['landmarks']==8 and match['error_px']<12:
            result=registered(source,match,out)
            result['selection']='registered_multiview_template'
            result['quality_note'] = 'Modelo paramétrico ajustado à prancha. A fidelidade exige revisão.'
            return result
        source.close()
        del source,single
    # auto/humanoid/creature/universal: image-driven only (no fixed template).
    views={}
    if reference_manifest:
        from reference_views import load_manifest
        from character_views import register_explicit
        image,mask,report=extract(path)
        refs=load_manifest(reference_manifest)
        registered=register_explicit(mask,report.copy(),refs,report)
        if registered:views.update(registered)
    else:
        image,mask,report=extract(path,views)
    bones=fit(image,mask,mode,report)
    from character_seams import release
    mask,cuts=release(image,mask,bones,report) if not views else (mask,[])
    xyz,faces,normal,uv,side,avg=volume(image,mask,report,bones,views)
    if bones is None:bones=adaptive(xyz)
    skin=weights(xyz,bones,avg,report,cuts,image.size,mask)
    del avg
    png,size=texture(image,mask,out,bones,report,views)
    data,skin=encode(xyz,faces,normal,uv,side,png,size,skin,views)
    del png
    report['silhouettes']=silhouette_checks(xyz[faces])
    report['projection']=dict(width=image.width*1.8/max(image.size),height=image.height*1.8/max(image.size))
    report['texture_size']=size
    gc.collect()
    result,rig=attach(data,report['anatomy'],bones,skin)
    (out/'model.glb').write_bytes(result)
    return dict(report,engine='character_volume',profile='adaptive_v1',rig=rig,
                visual_approval=False,back_estimated=not bool(views))


if __name__=='__main__':
    import json,sys
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=True,parents=True)
    print(json.dumps(generate(Path(sys.argv[1]),out,sys.argv[3],Path(sys.argv[4]) if len(sys.argv)>4 else None),allow_nan=False))

