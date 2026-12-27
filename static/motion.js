// JavaScript | motion.js | Forge3D browser player, motion-only instructions
import * as THREE from 'three';
const $=id=>document.getElementById(id);
const moves=[
 ['Respirar','Respirar',/respir|breath|parado|repouso/],
 ['Block_with_the_sword','Defesa com espada',/bloque|defen|defes|block|aparar/],
 ['Sword_slash','Golpe de espada',/golpe|golpear|atac|ataque|slash|cort|attack|espadad/],
 ['Idle_with_a_sword','Em guarda',/guarda|^espada$|^sword$/],
 ['Action_dance','Dançar',/danc|bail/],
 ['Action_interact','Interagir',/intera/],
 ['Action_pick_up_from_a_table','Pegar objeto',/pegar|apanh|pick up/],
 ['Action_stand_up_from_sitting','Levantar da cadeira',/cadeira|stand up/],
 ['Move_get_up_from_the_ground','Levantar do chão',/levant|erguer|get up/],
 ['Idle_sitting','Sentado',/sentad|sitting/],
 ['Action_sit_down','Sentar',/sent|sit down/],
 ['Death_fall_backwards','Cair para trás',/morr|morte|cair|death|fall/],
 ['Dodge_roll','Esquiva',/esquiva|rolar|rolamento|dodge|roll/],
 ['Hit_knockback','Recuo de impacto',/recu|knockback/],
 ['Hit_to_the_chest','Impacto no peito',/peito|chest/],
 ['Hit_to_the_head','Impacto na cabeça',/cabeca|head/],
 ['Idle_arms_folded_waiting','Braços cruzados',/cruzad|folded/],
 ['Idle_talking','Conversar',/fal|convers|talk/],
 ['Jump_landing','Aterrissar',/aterr|pous|landing/],
 ['Jump_take_off','Impulso de salto',/impuls|take off/],
 ['Jump_in_the_air','Saltar',/salt|pul|jump/],
 ['Move_climb_up_1_m','Escalar',/escal|subir|climb/],
 ['Punch_jab_left_2','Jab esquerdo',/jab|soco esquer/],
 ['Punch_hook_right_2','Gancho direito',/gancho|hook/],
 ['Punch_cross_right_2','Cruzado direito',/soco|soc[ao]|punch/],
 ['Run_sprint','Disparar',/sprint|dispar/],
 ['Run_jog_forwards','Correr',/corr|trot|\brun|jog/],
 ['Strike_zombie_scratch','Arranhão',/arranh|scratch/],
 ['Walk_carrying','Caminhar com carga',/carga|carreg|carry/],
 ['Walk_crouched_forwards','Andar agachado',/(and|caminh|walk).*(agach|crouch)/],
 ['Walk_formal','Marchar',/march|formal/],
 ['Walk_zombie_forwards','Andar de zumbi',/(and|caminh|walk).*(zumb|zomb)/],
 ['Idle_zombie','Zumbi',/zumb|zomb/],
 ['Walk_forwards','Caminhar',/\band|caminh|walk|passos/],
 ['Idle_crouching','Agachar',/agach|abaix|crouch/],
 ['Idle_relaxed','Relaxar',/relax|idle|descans/]
];
const labels=new Map(moves.map(([key,title])=>[key,title]));
const normalize=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').trim().toLowerCase().replace(/_/g,' ');
export function resolveMotion(prompt,pose){
 const t=normalize(prompt);
 const exact=moves.find(([key,title])=>normalize(key)===t||normalize(title)===t);
 const match=exact||moves.find(([,title,re])=>re.test(t));
 const fallback={model:'Respirar',sling:'Idle_relaxed',combat:'Block_with_the_sword',bust:'Respirar',humanoid:'Respirar',adaptive:'Respirar'};
 if(pose==='adaptive'){
   const movement=[['Flutuar',/flutu|float/],['Ondular',/ondul|wave/],['Girar',/girar|spin/]].find(([,r])=>r.test(t));
   if(movement)return {name:movement[0],speed:'1',repeat:true};
 }
 return {name:t?match?.[0]:fallback[pose],speed:/lento|lenta|devagar|slow/.test(t)?'.5':/rapid|veloz|fast/.test(t)?'1.5':'1',
         repeat:!/(uma vez|sem repetir|once)/.test(t)};
}

export function createPlayer(invalidate,exitCompare){
 let root,mixer,clips,raw,pose,active,playing=false,last=0,epoch=0,storageKey,library=[],pending=0;
 const input=$('motionPrompt'),menu=$('clip'),bar=$('scrub'),play=$('playPause'),speed=$('speed'),loop=$('loop');
 const say=text=>$('motionInfo').textContent=text;
 function pause(){
   playing=false;play.textContent='Reproduzir';
 }
 function reset(){
   pause();mixer?.stopAllAction();active=null;bar.value=0;showTime();
   root?.updateMatrixWorld(true);invalidate();
 }
 function clear(){
   epoch++;pending++;library=[];reset();if(root)mixer.uncacheRoot(root);
   root=mixer=clips=raw=null;menu.replaceChildren();
   $('motions').classList.add('hidden');$('applyMotion').classList.add('hidden');
   $('importMotion').disabled=false;
 }
 function showTime(){
   $('timestamp').textContent=(+bar.value).toFixed(2).replace('.',',')+' s';
 }
 function seek(t){
   active.time=t;active.paused=true;mixer.update(0);bar.value=t;showTime();invalidate();
 }
 function select(){
   const clip=clips[+menu.value];
   reset();active=mixer.clipAction(clip);active.setLoop(THREE.LoopOnce,1);
   active.clampWhenFinished=true;active.play();bar.max=clip.duration;seek(0);
   const status=clip.guard?.review?'Revisar deformação ou contato':clip.guard?.reduced_range?'Amplitude muito reduzida · conferir a pose':clip.guard?.strength<1?'Amplitude ajustada após inspeção':'Movimento adaptado à pose';
   say((clip.origin|| (clip.name==='Respirar'||pose==='adaptive'?'Forge3D':'Quaternius · KinemIQ'))+' · '+clip.duration.toFixed(2).replace('.',',')+' s · '+status);
 }
 function start(){
   exitCompare();if(!active)select();
   if(active.time>=+bar.max-.0001)seek(0);
   last=performance.now();playing=true;play.textContent='Pausar';
 }
 function tick(){
   if(!playing)return;
   const now=performance.now(),time=active.time+Math.min(.15,(now-last)/1000)*Number(speed.value);
   last=now;
   if(time>=+bar.max&&!loop.checked){seek(+bar.max);pause();}
   else seek(time%Number(bar.max));
 }
 function apply(){
   if(!root)return;
   pending++;
   try{localStorage.setItem(storageKey,input.value);}catch{}
   const m=resolveMotion(input.value,pose);
   const text=normalize(input.value);
   const custom=clips.findIndex(c=>c.origin&&normalize(c.name)===text);
   const file=library.find(f=>{
     const title=normalize(f.slice(0,-4));
     return title===text||(!m.name&&text.length>=4&&title.includes(text))||
            (/\bsamba\b/.test(text)&&title.includes('samba'));
   });
   if(custom<0&&file){loadLibrary(file,m);return;}
   const i=custom>=0?custom:clips.findIndex(c=>c.name===m.name);
   if(i<0){reset();say(m.name?'Movimento incompatível com esta anatomia. Selecione uma ação disponível.':'Movimento não reconhecido. Selecione uma ação na lista ou importe um arquivo.');return;}
   menu.value=i;speed.value=m.speed;loop.checked=m.repeat;
   select();start();
 }
 function mount(obj,animations,data,variant,modelUrl,guard){
   if(!animations?.length||!obj.getObjectByName('mixamorigHips'))return;
   root=obj;clips=[...animations];raw=data;pose=variant;
   $('importMotion').classList.toggle('hidden',pose==='adaptive');
   document.querySelector('.motion-files a').classList.toggle('hidden',pose==='adaptive');
   const hips=root.getObjectByName('mixamorigHips');
   hips.userData.bindTranslation=hips.position.clone();
   storageKey='forge3d:motion:'+modelUrl;
   mixer=new THREE.AnimationMixer(root);
   clips.forEach((c,i)=>{
     c.guard=guard?.clips?.[c.name];
     menu.add(new Option((labels.get(c.name)||c.name)+(c.guard?.review?' · revisar':''),String(i)));
   });
   $('motions').classList.remove('hidden');$('applyMotion').classList.remove('hidden');
   apply();
   const id=epoch,initial=pending;
   if(pose==='adaptive')return;
   fetch('/api/motions',{cache:'no-store'}).then(r=>r.ok?r.json():[]).then(files=>{
     if(id!==epoch||!files.length)return;
     library=files;
     const group=document.createElement('optgroup');group.label='Pasta de movimentos';
     files.forEach((name,i)=>group.append(new Option(name.slice(0,-4),'file'+i)));
     menu.append(group);
     if(initial===pending&&input.value.trim())apply();
   }).catch(()=>{if(id===epoch)say('Biblioteca externa indisponível. Use a lista integrada ou importe um FBX.');});
 }
 function addImported(imported){
   const first=clips.length;
   for(const c of imported){menu.add(new Option(c.name,String(clips.length)));clips.push(c);}
   menu.value=first;
 }
 async function loadLibrary(file,m){
   const serial=++pending;
   reset();say('Carregando '+file+'…');
   menu.value=String(Math.max(0,clips.findIndex(c=>c.libraryFile===file)));
   try{
     if(clips[+menu.value]?.libraryFile!==file){
       const {readMotion}=await import('./motion-io.js?v=3');
       const response=await fetch('/api/motions/'+encodeURIComponent(file));
       if(!response.ok)throw Error('Arquivo indisponível.');
       const data=await response.blob();
       if(serial!==pending)return;
       const imported=await readMotion(new File([data],file),root,pose);
       if(serial!==pending)return;
       imported.forEach(c=>c.libraryFile=file);
       addImported(imported);
     }
     speed.value=m.speed;loop.checked=m.repeat;select();start();
   }catch(err){if(serial===pending)say('Falha ao abrir '+file+'. '+err.message);}
 }
 play.onclick=()=>playing?pause():start();
 $('rest').onclick=()=>{reset();say('Pose original da prancha. Reproduza para retomar o movimento selecionado.');};
 menu.onchange=()=>{
   pending++;
   if(menu.value.startsWith('file'))return loadLibrary(library[Number(menu.value.slice(4))],{speed:speed.value,repeat:loop.checked});
   select();start();
 };
 bar.oninput=()=>{const t=+bar.value;exitCompare();if(!active)select();pause();seek(t);};
 $('applyMotion').onclick=apply;
 input.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing){e.preventDefault();if(root)apply();else if($('fileInput').files.length)$('btnImageGen').click();}};
 $('importMotion').onclick=()=>$('motionFile').click();
 $('motionFile').onchange=async e=>{
   const file=e.target.files[0],id=epoch;e.target.value='';
   if(!file||!root)return;
   pending++;reset();$('importMotion').disabled=true;say('Adaptando o movimento ao esqueleto…');
   try{
     const {readMotion}=await import('./motion-io.js?v=3');
     if(id!==epoch)return;
     const imported=await readMotion(file,root,pose);
     if(id!==epoch)return;
     addImported(imported);speed.value='1';select();start();
   }catch(err){if(id===epoch)say('Falha ao importar. '+err.message);}
   finally{if(id===epoch)$('importMotion').disabled=false;}
 };
 $('saveMotion').onclick=async()=>{
   const id=epoch;
   try{
     const {saveMotion}=await import('./motion-io.js?v=3');
     if(id===epoch)saveMotion(raw,clips[+menu.value],+speed.value,pose);
   }catch(err){say('Falha ao exportar. '+err.message);}
 };
 return {tick,clear,mount,reset};
}

