// JavaScript | motion-io.js | local humanoid retargeting and single-clip GLB export
import * as T from 'three';
import {FBXLoader} from 'three/addons/loaders/FBXLoader.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';

const key=name=>name.toLowerCase().replace(/[^a-z0-9]/g,'').replace(/^.*mixamorig\d*/,'');
const aliases={hips:'pelvis',spine:'spine01',spine1:'spine02',spine2:'spine03',neck:'neck01'};
for(const [side,suffix] of [['left','l'],['right','r']]){
  for(const [bone,id] of Object.entries({shoulder:'clavicle',arm:'upperarm',forearm:'lowerarm',hand:'hand',upleg:'thigh',leg:'calf',foot:'foot',toebase:'ball'}))
    aliases[side+bone]=id+suffix;
}
function transfer(source,target,pose,clip,name){
  const bones=new Map(),pairs=[];
  source.updateMatrixWorld(true);target.updateMatrixWorld(true);
  source.traverse(o=>{if(o.name)bones.set(key(o.name),o);});
  target.traverse(o=>{
    if(!o.isBone)return;
    const id=key(o.name),src=bones.get(id)||bones.get(aliases[id]);
    if(src)pairs.push({src,id,bone:o,inv:src.getWorldQuaternion(new T.Quaternion()).invert(),values:[]});
  });
  const hips=pairs.find(p=>p.id==='hips'),head=pairs.find(p=>p.id==='head');
  if(!hips||!head||pairs.length<10)throw Error('Esqueleto incompatível. Use o humanoide do Mixamo ou KinemIQ.');
  const frameCount=Math.ceil(clip.duration*30)+1;
  if(!Number.isFinite(frameCount)||frameCount<2||frameCount>5401)throw Error('Use um clipe de até 3 minutos.');
  const times=[],positions=[],mixer=new T.AnimationMixer(source);
  const act=mixer.clipAction(clip);act.setLoop(T.LoopOnce,1);act.clampWhenFinished=true;act.play();
  const height=head.src.getWorldPosition(new T.Vector3()).distanceTo(hips.src.getWorldPosition(new T.Vector3()));
  const bindOffset=bone=>new T.Vector3().setFromMatrixPosition(bone.matrixWorld);
  const ratio=bindOffset(head.bone).distanceTo(bindOffset(hips.bone))/Math.max(height,.0001);
  const byId=new Map(pairs.map(p=>[p.id,p]));
  let moved=false,origin;
  for(let i=0;i<frameCount;i++){
    const time=i*clip.duration/(frameCount-1);
    times.push(time);mixer.setTime(time);source.updateMatrixWorld(true);
    const pos=hips.src.getWorldPosition(new T.Vector3());
    if(!i)origin=pos.clone();
    positions.push(pos.sub(origin).multiplyScalar(ratio));
    const world=new Map(),adapted=new Map();
    for(const p of pairs){
      let parent=p.bone.parent;
      while(parent&&!world.has(parent))parent=parent.parent;
      const basis=world.get(parent)||new T.Quaternion();
      const delta=p.src.getWorldQuaternion(new T.Quaternion()).multiply(p.inv);
      world.set(p.bone,delta);
      const local=basis.clone().invert().multiply(delta).normalize();
      const arm=/arm|hand|shoulder/.test(p.id),sword=arm&&p.id.startsWith('right')&&pose==='model';
      const actualParent=adapted.get(parent)||new T.Quaternion();
      // Mixamo's T-pose and the lowered arm in the drawing have different bind axes.
      // Align elbow and wrist directions instead of rotating both by the same angle.
      if(p.id.endsWith('arm')&&!sword&&pose!=='combat'){
        const side=p.id.startsWith('left')?'left':'right';
        const fore=p.id.endsWith('forearm');
        const child=byId.get(side+(fore?'hand':'forearm'));
        if(child){
          const v=child.src.getWorldPosition(new T.Vector3()).sub(p.src.getWorldPosition(new T.Vector3()));
          v.applyQuaternion(actualParent.clone().invert()).normalize();
          const sign=side==='left'?1:-1;
          if(!fore)v.x=sign*Math.max(.12,v.x*sign);
          else if(v.z<.15)v.x=sign*Math.max(-.16,v.x*sign);
          local.setFromUnitVectors(child.bone.position.clone().normalize(),v.normalize());
        }
      }
      const gain=pose==='combat'?(arm?0:.42):sword?.25:arm?.72:.82;
      const angle=local.angleTo(new T.Quaternion());
      const cap=sword?.32:p.id.endsWith('hand')?.45:1.24;
      const q=new T.Quaternion().slerp(local,Math.min(gain,cap/Math.max(.001,angle))).normalize();
      adapted.set(p.bone,actualParent.clone().multiply(q));
      if(!Number.isFinite(q.w))throw Error('Rotação inválida no arquivo.');
      if(i&&1-Math.abs(q.dot(p.first))>1e-5)moved=true;
      if(!i)p.first=q;
      if(p.prev&&q.dot(p.prev)<0)q.set(-q.x,-q.y,-q.z,-q.w);
      p.prev=q;p.values.push(...q.toArray());
    }
  }
  mixer.stopAllAction();mixer.uncacheRoot(source);
  const tracks=pairs.map(p=>new T.QuaternionKeyframeTrack(p.bone.name+'.quaternion',times,p.values));
  const xyz=[],end=positions.at(-1).clone();end.y=0;
  positions.forEach((offset,i)=>{
    offset.addScaledVector(end,-i/(frameCount-1)).clampLength(0,.44);
    if(offset.length()>.002)moved=true;
    xyz.push(...offset.add(hips.bone.userData.bindTranslation||hips.bone.position).toArray());
  });
  if(!moved||!xyz.every(Number.isFinite))throw Error('Sem movimento compatível nos ossos reconhecidos.');
  tracks.push(new T.VectorKeyframeTrack(hips.bone.name+'.position',times,xyz));
  const result=new T.AnimationClip(name,clip.duration,tracks);
  result.origin='Importado · '+pairs.length+' ossos mapeados';
  return result;
}

export async function readMotion(file,target,pose){
  if(!/\.(glb|fbx)$/i.test(file.name)||file.size>64*1024*1024)throw Error('Selecione um FBX ou GLB de até 64 MB.');
  const data=await file.arrayBuffer(),manager=new T.LoadingManager();
  manager.setURLModifier(url=>/^(blob:|data:)/.test(url)?url:'data:,');
  let source,clips;
  if(/\.fbx$/i.test(file.name)){
    source=new FBXLoader(manager).parse(data,'');clips=source.animations;
  }else{
    // Animation imports only need the transform hierarchy. Avoid decoding and
    // uploading a second full-resolution atlas on constrained graphics devices.
    const header=new DataView(data);
    if(header.getUint32(0,true)!==0x46546c67)throw Error('Formato GLB inválido.');
    const bytes=new Uint8Array(data,20,header.getUint32(12,true));
    const document=JSON.parse(new TextDecoder().decode(bytes));
    for(const node of document.nodes){delete node.mesh;delete node.skin;delete node.camera;}
    for(const field of ['meshes','materials','textures','images','samplers','cameras'])delete document[field];
    const compact=new TextEncoder().encode(JSON.stringify(document));
    if(compact.length>bytes.length)throw Error('Não foi possível separar a animação do GLB.');
    bytes.fill(32);bytes.set(compact);
    const parsed=await new GLTFLoader(manager).parseAsync(data,'');source=parsed.scene;clips=parsed.animations;
  }
  try{
    // Some Mixamo exports include a second, empty "Take 001" stack.
    clips=clips.filter(c=>c.duration>0&&c.tracks.length);
    if(!clips.length)throw Error('O arquivo não tem animações.');
    const name=file.name.replace(/\.[^.]+$/,'');
    const own=source.getObjectByName('mixamorigHips')&&source.getObjectByName('Hakama');
    return clips.map(c=>{
      const title=clips.length===1?name:name+' · '+c.name;
      if(own&&c.tracks.every(t=>/^mixamorig\w+\.(quaternion|position)$/.test(t.name)&&target.getObjectByName(t.name.split('.')[0]))){
        const copy=c.clone();copy.name=title;copy.origin='GLB Forge3D';return copy;
      }
      return transfer(source,target,pose,c,title);
    });
  }finally{
    const maps=new Set();
    source.traverse(o=>{
      o.geometry?.dispose();o.skeleton?.dispose();
      for(const m of [].concat(o.material||[])){
        for(const t of Object.values(m))if(t?.isTexture)maps.add(t);
        m.dispose();
      }
    });
    maps.forEach(t=>{t.image?.close?.();t.dispose();});
  }
}

// Keep the original PNG, UVs, skeleton and toon materials byte-for-byte.
// Forge3D appends all animation data after the last mesh and skin buffer.
export function exportClip(raw,clip,rate){
  const view=new DataView(raw),len=view.getUint32(12,true);
  const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(raw,20,len)));
  const cut=Math.min(...doc.animations.flatMap(a=>a.samplers.map(s=>s.input)));
  const bv=doc.accessors[cut].bufferView;
  let offset=doc.bufferViews[bv].byteOffset;
  const payload=[new Uint8Array(raw,28+len,offset)];
  doc.accessors.length=cut;doc.bufferViews.length=bv;
  const anim={name:clip.name,channels:[],samplers:[]};doc.animations=[anim];
  function add(array,type,width){
    const data=new Float32Array(array);
    if(!data.every(Number.isFinite))throw Error('Dados inválidos no clipe.');
    const index=doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:data.byteLength})-1;
    offset+=data.byteLength;payload.push(data);
    const meta={bufferView:index,count:data.length/width,componentType:5126,type};
    if(width===1){meta.min=[data[0]];meta.max=[data.at(-1)];}
    return doc.accessors.push(meta)-1;
  }
  for(const track of clip.tracks){
    const [bone,prop]=track.name.split('.');
    const node=doc.nodes.findIndex(n=>n.name===bone);
    const rot=prop==='quaternion';
    if(node<0||(!rot&&prop!=='position'))throw Error('Canal de animação incompatível.');
    const input=add(track.times.map(t=>t/rate),'SCALAR',1);
    const output=add(track.values,rot?'VEC4':'VEC3',rot?4:3);
    const sampler=anim.samplers.push({input,output,interpolation:'LINEAR'})-1;
    anim.channels.push({sampler,target:{node,path:rot?'rotation':'translation'}});
  }
  doc.buffers[0].byteLength=offset;
  doc.asset.extras={pose:doc.asset.extras.pose,motion:clip.origin||clip.name};
  const json=new TextEncoder().encode(JSON.stringify(doc));
  const padded=(json.length+3)&~3;
  const header=new Uint32Array([0x46546c67,2,28+padded+offset,padded,0x4e4f534a]);
  return new Blob([header,json,new Uint8Array(padded-json.length).fill(32),new Uint32Array([offset,0x004e4942]),...payload],{type:'model/gltf-binary'});
}
export function saveMotion(raw,clip,rate,pose){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(exportClip(raw,clip,rate));
  a.download=pose+'-'+clip.name.replace(/[^\w-]+/g,'-').slice(0,80)+'.glb';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000);
}

