import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createPlayer } from './motion.js?v=characters5';

const $ = (id) => document.getElementById(id);
const els = {
  healthPill: $('healthPill'), healthText: $('healthText'),
  pageTitle: $('pageTitle'), pageSub: $('pageSub'),
  views: { create: $('view-create'), assets: $('view-assets'), engines: $('view-engines') },
  navItems: Array.from(document.querySelectorAll('.nav-item[data-view]')),
  modeTabs: Array.from(document.querySelectorAll('.mode-tab[data-mode]')),
  modePanes: { text: $('mode-text'), image: $('mode-image'), preset: $('mode-preset') },
  promptInput: $('promptInput'), btnTextGen: $('btnTextGen'),
  promptChips: Array.from(document.querySelectorAll('.chip[data-prompt]')),
  dropzone: $('dropzone'), fileInput: $('fileInput'), dropInner: $('dropInner'),
  inputPreview: $('inputPreview'), clearBtn: $('clearBtn'),
  removeBg: $('removeBg'), mcRes: $('mcRes'), resVal: $('resVal'),
  btnImageGen: $('btnImageGen'),
  assetCards: Array.from(document.querySelectorAll('.preset-card[data-kind]')),
  pWidth: $('pWidth'), pWidthVal: $('pWidthVal'),
  pHeight: $('pHeight'), pHeightVal: $('pHeightVal'),
  pDepth: $('pDepth'), pDepthVal: $('pDepthVal'),
  btnPresetGen: $('btnPresetGen'),
  statusDot: $('statusDot'), statusText: $('statusText'),
  viewer: $('viewer'), viewerEmpty: $('viewerEmpty'), canvas: $('threeCanvas'),
  overlay: $('viewerOverlay'), overlayText: $('overlayText'),
  downloadObj: $('downloadObj'), downloadGlb: $('downloadGlb'),
  metaInfo: $('metaInfo'), previewSub: $('previewSub'),
  jobsList: $('jobsList'), refreshJobsBtn: $('refreshJobsBtn'),
};

let state = { kind: 'crate', selectedFile: null, referenceFiles: {}, pollTimer: null, busy: false };

function setStatus(text, mode='idle') {
  els.statusText.textContent = text;
  els.statusDot.className = 'dot ' + (mode === 'busy' ? 'busy' : mode === 'ok' ? 'ok' : mode === 'err' ? 'err' : 'idle');
}
function setOverlay(show, text='gerando...'){ els.overlay.classList.toggle('hidden', !show); els.overlayText.textContent = text; }
function setBusy(busy){
  state.busy = busy;
  [els.btnTextGen, els.btnImageGen, els.btnPresetGen].forEach(b => { if(b) b.disabled = busy; });
  document.querySelectorAll('.btn-label').forEach(el => {
    if (busy) { el.dataset.orig = el.dataset.orig || el.textContent; el.textContent = 'Gerando...'; }
    else if (el.dataset.orig) { el.textContent = el.dataset.orig; }
  });
}
function setDownloads({objUrl, glbUrl}){
  const set = (el, url, name) => {
    if(!el) return;
    if(url){ el.href=url; el.classList.remove('disabled'); if(name) el.download = name; }
    else { el.href='#'; el.classList.add('disabled'); }
  };
  set(els.downloadObj, objUrl && /\.obj(\?|$)/i.test(objUrl) ? objUrl : null, objUrl ? objUrl.split('/').pop() : 'model.obj');
  set(els.downloadGlb, glbUrl && /\.glb(\?|$)/i.test(glbUrl) ? glbUrl : null, 'model.glb');
}
async function fetchJson(url, opts={}){
  const r = await fetch(url, opts);
  const data = await r.json().catch(()=> ({}));
  if(!r.ok) throw new Error(data.detail || data.message || `HTTP ${r.status}`);
  return data;
}
function escapeHtml(s){ return String(s).replace(/[&<>\"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',"'":'&#39;'}[m])); }

// nav
function switchView(name){
  els.navItems.forEach(n => n.classList.toggle('active', n.dataset.view === name));
  Object.entries(els.views).forEach(([k,el]) => { if(el) el.classList.toggle('hidden', k !== name); });
  if(name === 'create'){ els.pageTitle.textContent='Criar modelo 3D'; els.pageSub.textContent='Gere assets 3D com texto, imagem ou presets — tudo local na sua máquina.'; }
  if(name === 'assets'){ els.pageTitle.textContent='Meus Assets'; els.pageSub.textContent='Modelos que você gerou localmente.'; refreshJobs(); }
  if(name === 'engines'){ els.pageTitle.textContent='Motores'; els.pageSub.textContent='O que está rodando na sua versão local.'; refreshHealth(); }
}
els.navItems.forEach(n => n.addEventListener('click', () => switchView(n.dataset.view)));

// mode tabs
function switchMode(name){
  els.modeTabs.forEach(t => t.classList.toggle('active', t.dataset.mode === name));
  Object.entries(els.modePanes).forEach(([k,el]) => { if(el) el.classList.toggle('active', k === name); });
}
els.modeTabs.forEach(t => t.addEventListener('click', () => switchMode(t.dataset.mode)));

// prompt chips
els.promptChips.forEach(chip => chip.addEventListener('click', () => {
  els.promptInput.value = chip.dataset.prompt || chip.textContent;
  els.promptInput.focus();
}));

// health
async function refreshHealth(){
  try{
    const h = await fetchJson('/api/health');
    for(const [key,name] of Object.entries({sf3d:'Stable Fast 3D',spar3d:'SPAR3D',trellis2:'TRELLIS.2'})){
      const option=document.querySelector('#engineMode option[value="'+key+'"]');
      const info=h.engines?.[key];
      if(option){option.disabled=!info?.available;option.textContent=info?.available?name+' (opcional)':name+' (indisponível)';option.title=info?.note||'';}
    }
    const recon = h.engines?.local_recon_advanced;
    const hm = h.engines?.image_to_3d_heightmap;
    const proc = h.engines?.procedural;
    const ok = proc?.available || hm?.available;
    let label = 'motores locais ativos';
    if (hm?.available && proc?.available) label = 'Texto/Presets + Imagem→3D local ativos';
    if(h.engines?.sheet_swordsman?.available) label='Pranchas · TripoSR · Presets';
    els.healthText.textContent = label;
    els.healthPill.className = 'status-pill ' + (ok ? 'ok' : 'bad');
    if(!currentObject) els.metaInfo.textContent=h.engines?.sheet_swordsman?.available?'Processamento local • detecção automática':'Servidor anterior • use o novo servidor para pranchas';
  } catch {
    els.healthText.textContent = 'backend offline';
    els.healthPill.className = 'status-pill bad';
  }
}
refreshHealth(); setInterval(refreshHealth, 8000);

// preset controls
const kindDefaults = {
  crate:{w:1,h:1,d:1}, barrel:{w:0.45,h:1.2,d:0.45}, pedestal:{w:0.8,h:1,d:0.8}, rock:{w:0.7,h:0.7,d:0.7},
  wall:{w:2,h:1.2,d:0.25}, ramp:{w:1.2,h:0.8,d:2}, stairs:{w:1.2,h:1,d:1.8}, coin:{w:0.6,h:0.12,d:0.6},
  sign:{w:0.9,h:1.4,d:0.2}, table:{w:1.4,h:0.75,d:0.9}, tree:{w:0.8,h:1.8,d:0.8}, sword:{w:0.25,h:1.4,d:0.08},
  shield:{w:0.8,h:1,d:0.12}, house:{w:1.6,h:1.4,d:1.6}, platform:{w:2,h:0.2,d:2}, tower:{w:0.8,h:2.2,d:0.8},
  chair:{w:0.7,h:0.9,d:0.7}, chest:{w:1,h:0.7,d:0.7}
};
function syncVals(){
  els.pWidthVal.textContent = Number(els.pWidth.value).toFixed(1);
  els.pHeightVal.textContent = Number(els.pHeight.value).toFixed(1);
  els.pDepthVal.textContent = Number(els.pDepth.value).toFixed(1);
}
function applyKind(kind){
  state.kind = kind;
  els.assetCards.forEach(c => c.classList.toggle('active', c.dataset.kind === kind));
  const d = kindDefaults[kind] || {w:1,h:1,d:1};
  els.pWidth.value = d.w; els.pHeight.value = d.h; els.pDepth.value = d.d;
  syncVals();
}
els.assetCards.forEach(c => c.addEventListener('click', () => applyKind(c.dataset.kind)));
[els.pWidth,els.pHeight,els.pDepth].forEach(i => i.addEventListener('input', syncVals));
applyKind('crate');

// image selection
function showPreview(file){
  if(els.inputPreview.src.startsWith('blob:')) URL.revokeObjectURL(els.inputPreview.src);
  state.selectedFile = file;
  const url = URL.createObjectURL(file);
  els.inputPreview.src = url; els.inputPreview.classList.remove('hidden');
  els.dropInner.classList.add('hidden'); els.clearBtn.classList.remove('hidden'); els.dropzone.classList.add('has-image');
  setStatus(`imagem pronta: ${file.name}`, 'ok');
}
function clearFile(e){ if(e) e.stopPropagation(); state.selectedFile=null; els.fileInput.value=''; els.inputPreview.src=''; els.inputPreview.classList.add('hidden'); els.dropInner.classList.remove('hidden'); els.clearBtn.classList.add('hidden'); els.dropzone.classList.remove('has-image'); setStatus('pronto para gerar.','idle'); }
els.clearBtn.addEventListener('click', clearFile);
els.dropzone.addEventListener('click', (e)=>{ if(e.target===els.clearBtn) return; els.fileInput.click(); });
els.fileInput.addEventListener('change', ()=>{ const f=els.fileInput.files&&els.fileInput.files[0]; if(f) showPreview(f); });
['dragenter','dragover'].forEach(evt=>els.dropzone.addEventListener(evt,(e)=>{e.preventDefault(); els.dropzone.classList.add('drag');}));
['dragleave','drop'].forEach(evt=>els.dropzone.addEventListener(evt,(e)=>{e.preventDefault(); els.dropzone.classList.remove('drag');}));
els.dropzone.addEventListener('drop',(e)=>{ const f=e.dataTransfer&&e.dataTransfer.files&&e.dataTransfer.files[0]; if(f&&f.type.startsWith('image/')) showPreview(f); });
// Individually labeled turnaround slots. No arbitrary unlabeled fusion.
const referenceRoles = [
  ['back','Costas'], ['profile_right','Perfil direito'], ['profile_left','Perfil esquerdo'],
  ['front_threequarter_right','Frente ¾ direito'], ['front_threequarter_left','Frente ¾ esquerdo'],
  ['back_threequarter_right','Costas ¾ direito'], ['back_threequarter_left','Costas ¾ esquerdo'],
];
const referenceControls = new Map();
function updateReferenceCount(){
  const count=Object.keys(state.referenceFiles).length;
  $('referenceCount').textContent=count+'/7 extras';
  const characterModes=['auto','humanoid','creature','universal'];
  $('referenceModeNote').textContent=characterModes.includes($('engineMode')?.value)
    ? 'Até 8 imagens no total; 20 MB cada, 80 MB combinadas.'
    : 'Este motor usa somente a frente. Extras serão guardadas localmente, não fundidas.';
}
function clearReference(role){
  const c=referenceControls.get(role);
  if(!c)return;
  if(c.url) URL.revokeObjectURL(c.url);
  c.url=null;c.input.value='';c.preview.removeAttribute('src');c.preview.classList.add('hidden');
  c.caption.textContent='Adicionar';c.remove.classList.add('hidden');c.card.classList.remove('filled');
  delete state.referenceFiles[role];updateReferenceCount();
}
function chooseReference(role,file){
  if(!file)return;
  if(!file.type.startsWith('image/')||file.size>20*1024*1024){
    setStatus('Selecione JPG, PNG ou WebP de até 20 MB.','err');return;
  }
  clearReference(role);
  const c=referenceControls.get(role);state.referenceFiles[role]=file;
  c.url=URL.createObjectURL(file);c.preview.src=c.url;c.preview.classList.remove('hidden');
  c.caption.textContent=file.name;c.remove.classList.remove('hidden');c.card.classList.add('filled');
  updateReferenceCount();
}
for(const [role,label] of referenceRoles){
  const card=document.createElement('div');card.className='reference-card';
  const input=document.createElement('input');input.type='file';input.accept='image/png,image/jpeg,image/webp';input.hidden=true;input.id='reference_'+role;
  const add=document.createElement('button');add.type='button';add.className='reference-add';add.setAttribute('aria-label','Selecionar '+label);
  const title=document.createElement('b');title.textContent=label;
  const preview=document.createElement('img');preview.alt='';preview.className='hidden';
  const caption=document.createElement('span');caption.textContent='Adicionar';
  add.append(title,preview,caption);
  const remove=document.createElement('button');remove.type='button';remove.className='reference-remove hidden';remove.textContent='×';remove.setAttribute('aria-label','Remover '+label);
  add.addEventListener('click',()=>input.click());
  input.addEventListener('change',()=>chooseReference(role,input.files?.[0]));
  remove.addEventListener('click',()=>clearReference(role));
  add.addEventListener('dragover',e=>e.preventDefault());
  add.addEventListener('drop',e=>{e.preventDefault();chooseReference(role,e.dataTransfer?.files?.[0]);});
  card.append(input,add,remove);$('referenceGrid').append(card);
  referenceControls.set(role,{card,input,preview,caption,remove,url:null});
}
$('clearReferenceViews').addEventListener('click',()=>referenceRoles.forEach(([role])=>clearReference(role)));
$('engineMode').addEventListener('change',updateReferenceCount);
updateReferenceCount();
if (els.mcRes) els.mcRes.addEventListener('input', ()=> els.resVal.textContent = els.mcRes.value);

els.dropzone.addEventListener('keydown',e=>{if(e.target===els.dropzone&&['Enter',' '].includes(e.key)){e.preventDefault();els.fileInput.click();}});
// three viewer
let grid,floor,shadowFloor,studioRig,currentResult,comparing=false,frameHeight=2.125,frameWidth=1.33,activeLoad=0;
let renderer, scene, camera, controls, currentObject;
const player=createPlayer(()=>scene?.userData.invalidate?.(),()=>{if(comparing)lookAtAngle(0);});
function initViewer(){
  const w=els.viewer.clientWidth, h=els.viewer.clientHeight;
  renderer = new THREE.WebGLRenderer({canvas: els.canvas, antialias:true, alpha:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
  renderer.setSize(w,h,false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  scene = new THREE.Scene();
  camera = new THREE.OrthographicCamera(-1,1,1,-1,0.01,100);
  camera.position.set(2.2,1.6,2.2);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.06; controls.target.set(0,0.5,0);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.0));
  const key = new THREE.DirectionalLight(0xffffff, 1.8); key.position.set(3,4,2); scene.add(key);
  const fill = new THREE.DirectionalLight(0x8ecae6, 0.7); fill.position.set(-3,2,-2); scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffd6a5, 0.6); rim.position.set(-2,3,3); scene.add(rim);
  const legacyLights=scene.children.filter(o=>o.isLight);
  const soft=new THREE.HemisphereLight(0xfffaff,0xc9cad8,1.45);
  const main=new THREE.DirectionalLight(0xfff2df,2.15); main.position.set(-3,4,4);
  const bounce=new THREE.DirectionalLight(0xc9dfff,.72);bounce.position.set(4,2,2);
  const edge=new THREE.DirectionalLight(0xfff4ed,2.15);edge.position.set(2,3,-4);
  const lamps=[soft,main,bounce,edge];scene.add(...lamps);
  renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  main.castShadow=true;
  Object.assign(main.shadow.camera,{left:-2.1,right:2.1,top:2.1,bottom:-2.1,near:.1,far:12});
  main.shadow.camera.updateProjectionMatrix();main.shadow.mapSize.set(1024,1024);
  main.shadow.normalBias=.006;main.shadow.bias=-.00025;
  shadowFloor=new THREE.Mesh(new THREE.PlaneGeometry(10,10),new THREE.ShadowMaterial({color:0x3f4661,opacity:.19}));
  shadowFloor.rotation.x=-Math.PI/2;shadowFloor.position.y=-.007;shadowFloor.receiveShadow=true;scene.add(shadowFloor);
  studioRig=enabled=>{
    legacyLights.forEach(l=>l.visible=!enabled);lamps.forEach(l=>l.visible=enabled);
    shadowFloor.visible=renderer.shadowMap.enabled=enabled;
  };
  studioRig(false);
  grid = new THREE.GridHelper(6, 24, 0x334155, 0x1e293b); grid.position.y = -0.001; scene.add(grid);
  floor = new THREE.Mesh(new THREE.CircleGeometry(3.2, 64), new THREE.MeshBasicMaterial({color:0x0b1220, transparent:true, opacity:0.75}));
  floor.rotation.x = -Math.PI/2; floor.position.y = -0.002; scene.add(floor);
  let dirty=true;
  scene.userData.invalidate=()=>{dirty=true;};
  els.canvas.addEventListener('webglcontextlost',e=>{
    e.preventDefault();player.reset();
    setStatus('A memória gráfica ficou indisponível. Aguardando o navegador restaurar a prévia.','err');
  });
  els.canvas.addEventListener('webglcontextrestored',()=>{
    scene.userData.invalidate();setStatus('Prévia restaurada. Selecione o movimento para continuar.','idle');
  });
  controls.addEventListener('change',scene.userData.invalidate);
  (function anim(){requestAnimationFrame(anim);
    if(document.hidden||!els.viewer.clientWidth)return;
    player.tick();
    if(controls.enabled) controls.update();
    if(dirty){renderer.render(scene,camera);dirty=false;}
  })();
  new ResizeObserver(onResize).observe(els.viewer);
  onResize();
}
function onResize(){
  const w=els.viewer.clientWidth,h=els.viewer.clientHeight;
  if(!w||!h) return;
  const height=Math.max(frameHeight,frameWidth*h/w);
  camera.top=height/2;camera.bottom=-height/2;
  camera.right=height*w/h/2;camera.left=-camera.right;
  camera.updateProjectionMatrix();renderer.setSize(w,h,false);
  $('original').style.height=(h*frameHeight/height)+'px';
  syncSplit();
  scene.userData.invalidate();
}
function disposeModel(root){
  const maps=new Set();
  root.traverse(o=>{
    o.skeleton?.dispose();
    o.geometry?.dispose();
    for(const mat of [].concat(o.material||[])){ if(mat.map)maps.add(mat.map);mat.dispose(); }
  });
  for(const map of maps){map.image?.close?.();map.dispose();}
}
function clearModel(){
  player.clear();
  if(!currentObject) return;
  scene.remove(currentObject);disposeModel(currentObject);currentObject=null;
  els.viewerEmpty.classList.remove('hidden');scene.userData.invalidate();
}
function setCompare(value){
  comparing=value;
  if(shadowFloor)shadowFloor.visible=!value&&currentResult?.engine==='character_volume';
  $('comparison').classList.toggle('hidden',!value);
  $('compare').setAttribute('aria-pressed',String(value));
  controls.enabled=!value;
}
function lookAtAngle(angle,aligned=false){
  if(!currentObject)return;
  if(aligned)player.reset();
  currentObject.updateMatrixWorld(true);
  controls.autoRotate=false;$('rotate').setAttribute('aria-pressed','false');
  setCompare(aligned);
  controls.reset();
  const box=new THREE.Box3().setFromObject(currentObject,true);
  const center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3());
  if(aligned){
    const variant=$('variant').value;
    if(currentResult?.projection){
      frameHeight=currentResult.projection.height;frameWidth=currentResult.projection.width;
      center.set(0,frameHeight/2,0);
    }
    else if(variant==='combat'){center.set(-.06,.833,0);frameWidth=1.12;frameHeight=1.79;}
    else if(variant==='sling'){center.set(-.008,.928,0);frameWidth=.676;frameHeight=1.94;angle=180;}
    else {center.set(.135,1.0005,0);frameWidth=1.33;frameHeight=2.125;}
  }
  else {frameWidth=1.12*Math.hypot(size.x,size.z);frameHeight=1.11*size.y;}
  const a=angle*Math.PI/180;
  camera.position.copy(center).add(new THREE.Vector3(5*Math.sin(a),angle===26?.53:0,5*Math.cos(a)));
  camera.zoom=1;controls.target.copy(center);camera.lookAt(center);controls.update();onResize();
}
function frameObject(obj){
  const sheet=['sheet_swordsman','character_volume'].includes(currentResult?.engine);
  const volume=currentResult?.engine==='character_volume';
  studioRig(volume);
  if(volume)obj.traverse(o=>{if(o.isMesh){o.castShadow=true;o.receiveShadow=false;}});
  grid.visible=floor.visible=!sheet;
  scene.background=sheet?new THREE.Color(0xf7f7f8):null;
  renderer.toneMapping=sheet?THREE.NoToneMapping:THREE.ACESFilmicToneMapping;
  if(!sheet){
    const size=new THREE.Box3().setFromObject(obj).getSize(new THREE.Vector3());
    obj.scale.multiplyScalar(1.6/Math.max(size.x,size.y,size.z,.001));
    const box=new THREE.Box3().setFromObject(obj);
    obj.position.y-=box.min.y;
  }
  lookAtAngle(volume?26:sheet?0:35);
  if(!sheet){camera.position.y+=2;controls.update();}
}
function tint(root){
  root.traverse(o=>{ if(o.isMesh){
    const hasColors = !!(o.geometry && o.geometry.attributes && o.geometry.attributes.color);
    const mat = o.material;
    const hasMap = !!(mat && (mat.map || mat.emissiveMap || mat.normalMap));
    const hasVertexColorsOnMat = !!(mat && mat.vertexColors);
    if (hasMap) {
      // Preserve textured GLB material (from TripoSR/mesh_post texture projection)
      o.material = mat.clone ? mat.clone() : mat;
      o.material.side = THREE.DoubleSide;
      if ('roughness' in o.material && (o.material.roughness === undefined || o.material.roughness === null)) o.material.roughness = 0.85;
      if ('metalness' in o.material && (o.material.metalness === undefined || o.material.metalness === null)) o.material.metalness = 0.05;
      o.material.needsUpdate = true;
      return;
    }
    if (hasVertexColorsOnMat || hasColors) {
      o.material = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.78, metalness: 0.05, vertexColors: true });
      o.material.side = THREE.DoubleSide;
      return;
    }
    o.material = new THREE.MeshStandardMaterial({ color: 0xd8dbe2, roughness: 0.72, metalness: 0.08, vertexColors: false });
    o.material.side = THREE.DoubleSide;
  }});
}
async function loadModelFromJob(job,variant='model'){
  const serial=++activeLoad;
  if(!renderer) throw new Error('WebGL indisponível. O download continua disponível.');
  setCompare(false);clearModel();$('inspection').classList.add('hidden');
  const r=job.result_json||job.result||{};
  const glb=variant==='model'?r.glb_url:r.glb_url.replace(/model\.glb$/,variant+'.glb');
  let root,parsed,raw;
  if(glb){
    try{
      const response=await fetch(glb);
      if(!response.ok)throw new Error('Não foi possível abrir o GLB.');
      raw=await response.arrayBuffer();
      if(serial!==activeLoad)return;
      parsed=await new GLTFLoader().parseAsync(raw,new URL('.',response.url).href);
      root=parsed.scene;root.updateMatrixWorld(true);
    }
    catch(err){if(!r.obj_url)throw err;}
  }
  if(!root&&r.obj_url)root=await new OBJLoader().loadAsync(r.obj_url);
  if(serial!==activeLoad){if(root)disposeModel(root);return;}
  if(!root||new THREE.Box3().setFromObject(root).isEmpty())throw new Error('O arquivo não abriu no visualizador.');
  currentResult=r;
  const general=r.engine==='character_volume';
  const sheet=r.engine==='sheet_swordsman'||general;
  $('variant').classList.toggle('hidden',general);
  $('faceZoom').classList.toggle('hidden',r.anatomy==='adaptive');
  if(!sheet)tint(root);
  $('inspection').classList.toggle('hidden',!sheet);
  $('variant').value=variant;
  $('variant').querySelector('[value="combat"]').disabled=!r.variants?.combat;
  $('compare').disabled=variant!=='model'&&!r.variants?.combat;
  if(sheet){
    switchMode('image');
    root.traverse(o=>{
      if(o.material?.map)o.material.map.anisotropy=Math.min(renderer.capabilities.getMaxAnisotropy(),8);
      if(o.isSkinnedMesh)o.frustumCulled=false;
    });
    $('original').src=variant==='model'?r.reference_url:r.reference_url.replace('reference.png',variant+'.png');
    setDownloads({glbUrl:glb});
    els.downloadGlb.download=variant+'.glb';
  }
  const stats=r.variants?.[variant]||r;
  els.metaInfo.textContent=(sheet?'Prancha':r.engine||'Local')+' · '+Number(stats.faces||0).toLocaleString('pt-BR')+' triângulos';
  scene.add(root);currentObject=root;frameObject(root);els.viewerEmpty.classList.add('hidden');
  if(sheet&&parsed?.animations.length){
    els.metaInfo.textContent+=' · '+parsed.animations.length+' movimentos';
    player.mount(root,parsed.animations,raw,r.anatomy||variant,r.glb_url,stats.rig?.guard);
    if(r.selection==='registered_multiview')els.metaInfo.textContent+=' · 8 marcos · 3 poses';
    if(general){
      const anatomy={humanoid:'Corpo inteiro',bust:'Busto',adaptive:'Forma livre'}[r.anatomy];
      els.metaInfo.textContent=els.metaInfo.textContent.replace('Prancha',anatomy)+(r.reference_registration?.status==='registered_three_views'?' · Frente/perfil + textura de costas':r.views?' · Frente, perfil e costas da prancha':' · Costas estimadas');
    }
    if(Object.values(stats.silhouettes||{}).some(test=>test.review)){
      els.metaInfo.textContent+=' · Revisar partes soltas';
    }
  }
}
$('faceZoom').onclick=()=>{
  const face=currentObject?.getObjectByName('Face')||currentObject?.getObjectByName('mixamorigHead');
  if(!face)return;
  lookAtAngle(0);
  const b=new THREE.Box3().setFromObject(face,true);
  const center=face.isBone?face.getWorldPosition(new THREE.Vector3()):b.getCenter(new THREE.Vector3());
  camera.position.copy(center);camera.position.z+=5;
  controls.target.copy(center);frameHeight=.57;frameWidth=.54;
  controls.update();onResize();
};
document.querySelectorAll('[data-angle]').forEach(b=>b.onclick=()=>lookAtAngle(Number(b.dataset.angle)));
$('rotate').onclick=()=>{
  if(comparing)lookAtAngle(0);
  controls.autoRotate=!controls.autoRotate;
  $('rotate').setAttribute('aria-pressed',String(controls.autoRotate));
};
function syncSplit(){
  const ratio=Number($('split').value)/100;
  const w=$('comparison').clientWidth, imageWidth=$('original').clientWidth;
  $('comparison').style.setProperty('--split',ratio*100+'%');
  if(imageWidth)$('comparison').style.setProperty('--crop',Math.max(0,Math.min(100,50+(0.5-ratio)*100*w/imageWidth))+'%');
}
$('original').onload=syncSplit;
$('split').oninput=syncSplit;
$('compare').onclick=()=>lookAtAngle(0,!comparing);
$('variant').onchange=async e=>{
  setOverlay(true,'Abrindo pose…');
  try{await loadModelFromJob({result:currentResult},e.target.value);}
  catch(err){setStatus(err.message,'err');}finally{setOverlay(false);}
};
async function present(job){
  try{
    if((job.result_json?.engine||'').startsWith('heightmap')&&job.input_json?.engine_mode!=='heightmap'){
      ++activeLoad;clearModel();setDownloads({});$('inspection').classList.add('hidden');
      els.viewerEmpty.classList.remove('hidden');
      els.metaInfo.textContent='Reconstrução incompleta';
      setStatus('O motor antigo gerou apenas relevo. Reenvie a imagem no modo Automática.','err');
      return;
    }
    await loadModelFromJob(job);
    const r=job.result_json||{};
    if((r.engine||'').startsWith('heightmap'))setStatus('Apenas relevo. Reconstrução 3D indisponível.','err');
    else if(job.type==='image_to_3d'&&r.reference_registration?.status==='registered_three_views')setStatus('3 referências registradas. Revisão visual pendente.','idle');
    else if(job.type==='image_to_3d'&&r.reference_registration?.uploaded?.length>1)setStatus('Somente frente usada; extras guardadas. '+(r.reference_registration.reason||''),'idle');
    else if(job.type==='image_to_3d')setStatus('Arquivo aberto. Fidelidade visual pendente.','idle');
    else setStatus('Modelo aberto.','ok');
  }catch(e){setStatus(e.message,'err');}
}
function updateDownloads(job){
  const r = job.result_json || job.result || {};
  $('report').classList.toggle('hidden',!r.report_url);
  if(r.report_url)$('report').href=r.report_url;
  setDownloads({ objUrl: r.obj_url, glbUrl: r.glb_url });
}

// jobs/assets
async function refreshJobs(){
  try{
    const data = await fetchJson('/api/jobs?limit=40');
    const jobs = data.jobs || [];
    els.jobsList.innerHTML = '';
    if(!jobs.length){ els.jobsList.innerHTML = '<div class="empty-assets">Nenhum asset gerado ainda. Vá em <b>Criar</b> e gere seu primeiro modelo 3D.</div>'; return; }
    for(const job of jobs){
      const inp = job.input_json || {};
      const r = job.result_json || {};
      const label = inp.prompt || inp.kind || inp.filename || job.id;
      const engine = r.engine || job.engine || '';
      const card = document.createElement('div'); card.className='asset-card';
      const statusClass = job.status === 'done' ? 'ok' : (job.status === 'error' ? 'err' : 'run');
      card.innerHTML = `
        <div class="asset-thumb">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.1" width="34" height="34"><path d="M12 2 3 7l9 5 9-5-9-5Z"/><path d="M3 7v10l9 5 9-5V7"/><path d="M12 12v10"/></svg>
        </div>
        <div class="asset-body">
          <div class="asset-name">${escapeHtml(String(label)).slice(0,60)}</div>
          <div class="asset-meta">${escapeHtml(String(job.type||''))} • ${escapeHtml(String(engine))}</div>
        </div>
        <div class="asset-foot">
          <span class="badge ${statusClass}">${escapeHtml(String(job.status||''))}</span>
          <span class="asset-id">${escapeHtml(job.id)}</span>
        </div>`;
      card.addEventListener('click', async ()=>{ switchView('create'); await loadJob(job.id); });
      els.jobsList.appendChild(card);
    }
  }catch(e){ /* ignore */ }
}

async function loadJob(jobId){
  const job = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
    if(['sheet_swordsman','character_volume'].includes(job.result_json?.engine)){
      const query=new URLSearchParams(location.search);
      const motion=query.get('job')===jobId&&query.get('move');
      try{$('motionPrompt').value=(motion||localStorage.getItem('forge3d:motion:'+job.result_json.glb_url)||'').slice(0,160);}catch{}
    }
  updateDownloads(job);
  setStatus(`${job.status}: ${job.message||''}`, job.status==='error'?'err':(job.status==='done'?'ok':'busy'));
  const inp = job.input_json || {};
  els.previewSub.textContent = inp.prompt ? `prompt: ${inp.prompt}` : (inp.kind ? `preset: ${inp.kind}` : (inp.filename ? `imagem: ${inp.filename}` : `job ${job.id}`));
  if(job.status==='done'){
    await present(job);
  }
}
async function pollJob(jobId){
  try{
    const job = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
    setStatus(`${job.status}: ${job.message||''}`, job.status==='error'?'err':(job.status==='done'?'ok':'busy'));
    setOverlay(!['done','error'].includes(job.status), job.message || job.status || 'gerando...');
    updateDownloads(job);
    const inp = job.input_json || {};
    els.previewSub.textContent = inp.prompt ? `prompt: ${inp.prompt}` : (inp.kind ? `preset: ${inp.kind}` : (inp.filename ? `imagem: ${inp.filename}` : `job ${job.id}`));
    if(job.status==='done'){
      setBusy(false); setOverlay(false); refreshJobs();
      await present(job);
      return;
    }
    if(job.status==='error'){
      setBusy(false); setOverlay(false); refreshJobs();
      setStatus(`erro: ${job.message || 'falha na geração'}`, 'err');
      return;
    }
    state.pollTimer = setTimeout(()=>pollJob(jobId), 900);
  }catch(e){
    setBusy(false); setOverlay(false); setStatus(`erro: ${e.message}`, 'err');
  }
}

// actions
async function startText(){
  const prompt = (els.promptInput.value || '').trim();
  if(!prompt){ setStatus('digite um prompt para gerar o 3D.', 'err'); els.promptInput.focus(); return; }
  if(state.pollTimer){ clearTimeout(state.pollTimer); state.pollTimer=null; }
  setBusy(true); setOverlay(true,'interpretando prompt...'); setStatus('gerando 3D a partir do texto...', 'busy'); setDownloads({});
  try{
    const data = await fetchJson('/api/generate/text-to-3d', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ prompt }) });
    setStatus(`job criado (${data.kind || 'asset'})...`, 'busy');
    pollJob(data.job_id); refreshJobs();
  }catch(e){ setBusy(false); setOverlay(false); setStatus(`erro: ${e.message}`, 'err'); }
}
async function startImage(){
  if(!state.selectedFile){ setStatus('escolha uma imagem primeiro.', 'err'); return; }
  if(state.pollTimer){ clearTimeout(state.pollTimer); state.pollTimer=null; }
  setBusy(true); setOverlay(true,'enviando imagem...'); setStatus('convertendo imagem em 3D...', 'busy'); setDownloads({});
  const fd = new FormData();
  fd.append('image', state.selectedFile);
  for(const [role,file] of Object.entries(state.referenceFiles))fd.append('view_'+role,file);
  if(state.selectedFile.size+Object.values(state.referenceFiles).reduce((n,f)=>n+f.size,0)>80*1024*1024){setBusy(false);setOverlay(false);setStatus('As referências devem ocupar até 80 MB no total.','err');return;}
  fd.append('remove_bg', String(els.removeBg.checked));
  fd.append('foreground_ratio', '0.85');
  fd.append('mc_resolution', String(els.mcRes.value || 256));
  fd.append('engine_mode', String((document.getElementById('engineMode')||{}).value || 'auto'));
  try{
    const health=await fetchJson('/api/health');
    if(Object.keys(state.referenceFiles).length && health.reference_views?.api !== 1){throw new Error('Reabra o Forge3D para ativar os novos angulos. Nenhuma imagem foi enviada.');}
    if(!health.engines?.character_volume?.available && !['heightmap','triposr','sf3d','spar3d','trellis2'].includes(fd.get('engine_mode'))){
      throw new Error('Esta instância não tem o motor de personagens. Abra o Forge3D atualizado.');
    }
    const data = await fetchJson('/api/generate/image-to-3d', { method:'POST', body: fd });
    pollJob(data.job_id); refreshJobs();
  }catch(e){ setBusy(false); setOverlay(false); setStatus(`erro: ${e.message}`, 'err'); }
}
async function startPreset(){
  if(state.pollTimer){ clearTimeout(state.pollTimer); state.pollTimer=null; }
  setBusy(true); setOverlay(true,'gerando geometria...'); setStatus(`gerando preset ${state.kind}...`, 'busy'); setDownloads({});
  const params = { width: Number(els.pWidth.value), height: Number(els.pHeight.value), depth: Number(els.pDepth.value), seed: Math.floor(Math.random()*999999)+1 };
  try{
    const data = await fetchJson('/api/generate/procedural', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ kind: state.kind, params }) });
    pollJob(data.job_id); refreshJobs();
  }catch(e){ setBusy(false); setOverlay(false); setStatus(`erro: ${e.message}`, 'err'); }
}

if (els.btnTextGen) els.btnTextGen.addEventListener('click', startText);
if (els.btnImageGen) els.btnImageGen.addEventListener('click', startImage);
if (els.btnPresetGen) els.btnPresetGen.addEventListener('click', startPreset);
if (els.refreshJobsBtn) els.refreshJobsBtn.addEventListener('click', refreshJobs);
if (els.promptInput) els.promptInput.addEventListener('keydown', (e)=>{ if((e.ctrlKey||e.metaKey) && e.key==='Enter') startText(); });

// boot
try{initViewer();}catch(e){els.viewerEmpty.querySelector('p').textContent='WebGL indisponível';console.error(e);}
setDownloads({});
setStatus('pronto para gerar.', 'idle');
refreshJobs();
const requested=new URLSearchParams(location.search).get('job');
if(requested&&/^[a-f0-9]{12}$/.test(requested))loadJob(requested).catch(e=>setStatus(e.message,'err'));
