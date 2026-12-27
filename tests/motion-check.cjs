// Node.js | motion-check.cjs | Forge3D end-to-end on a generated job
const {chromium}=require('playwright-core'),assert=require('node:assert/strict'),fs=require('node:fs'),validator=require('gltf-validator');
(async()=>{
 const id=process.argv[2],dir='outputs/'+id+'/';
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
 try{
 const p=await browser.newPage({viewport:{width:1390,height:990}}),errors=[];
 p.on('pageerror',err=>{console.error(err);errors.push(err.message)});
 p.on('console',m=>{if(m.type()==='error'||m.text().includes('Context Lost')){console.log(m.text());errors.push(m.text())}});
 await p.goto((process.env.FORGE_URL||'http://127.0.0.1:8787')+'/?job='+id);
 await p.locator('#motions').waitFor({state:'visible',timeout:50000});
 const click=sel=>p.locator(sel).evaluate(el=>el.click()), txt=sel=>p.textContent(sel);
 const selected=()=>p.locator('#clip').evaluate(el=>el.selectedOptions[0].text);
 assert.equal(await selected(),'Respirar');assert.equal(await p.locator('#clip > option').count(),36);
 await click('#playPause');await click('#faceZoom');
 await p.waitForTimeout(700);await p.locator('#viewer').screenshot({path:dir+'portrait.png'});
 await click('[data-angle="0"]');
 async function request(prompt){
   await p.fill('#motionPrompt',prompt);await click('#applyMotion');console.log(prompt,await selected());
 }
 async function save(name){
   const wait=p.waitForEvent('download',{timeout:20000});
   await click('#saveMotion');
   const file=await wait;await file.saveAs(dir+name+'.glb');
   const b=fs.readFileSync(dir+name+'.glb');
   const v=await validator.validateBytes(new Uint8Array(b),{maxIssues:6});
   console.log(name,v.issues);assert.equal(v.issues.numErrors+v.issues.numWarnings,0);
   assert.equal(v.info.animationCount,1);assert(v.info.hasSkins&&v.info.hasTextures);
   const doc=JSON.parse(b.toString('utf8',20,20+b.readUInt32LE(12)));
   const a=doc.animations[0];return {name:a.name,duration:doc.accessors[a.samplers[0].input].max[0]};
 }
 await request('caminhar devagar uma vez');assert.equal(await selected(),'Caminhar');
 assert(!await p.isChecked('#loop'));assert.equal(await p.inputValue('#speed'),'.5');
 const duration=Number(await p.getAttribute('#scrub','max'));
 const walk=await save('walk-slow');assert(Math.abs(walk.duration-duration*2)<.001);
 await request('golpe de espada rápido');assert.equal(await selected(),'Golpe de espada');
 await p.locator('#scrub').evaluate(el=>{el.value=el.max*.53;el.dispatchEvent(new Event('input'))});
 await p.waitForTimeout(500);await p.locator('#viewer').screenshot({path:dir+'sword.png'});
 await request('teletransporte');assert.match(await txt('#motionInfo'),/não reconhecido/);
 for(const [i,file] of ['vendor/kinemiq/FBX/FBX/Run_sprint.fbx','vendor/kinemiq/GLB/GLB/Action_dance.glb',dir+'walk-slow.glb','Samba Dancing.fbx'].entries()){
   if(i===3){
     await request('samba');
     await p.waitForFunction(()=>document.getElementById('motionInfo').textContent.includes('18,20 s'));
   }else await p.setInputFiles('#motionFile',file);
   await p.waitForFunction(()=>!document.getElementById('importMotion').disabled);
   console.log(file,await txt('#motionInfo'),await selected());
   assert.equal(await p.locator('#clip > option').count(),37+i);
   if(!i)await save('fbx-sprint');
   if(i===3){
     await p.locator('#scrub').evaluate(el=>{el.value=el.max*.38;el.dispatchEvent(new Event('input'))});
     await p.waitForTimeout(500);await p.locator('#viewer').screenshot({path:dir+'mixamo.png'});
     assert(fs.statSync(dir+'mixamo.png').size>14000,'Empty preview');
     const samba=await save('mixamo-dance');assert(Math.abs(samba.duration-18.2)<.01);
   }
 }
 assert.equal(errors.length,0);console.log('MOVEMENT PASS');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

