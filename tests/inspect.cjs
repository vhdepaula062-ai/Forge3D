// JS | inspect.cjs | Node + Chrome | render exported GLBs with the shipped Three runtime
const {chromium}=require('playwright-core'), fs=require('node:fs'), path=require('node:path'), validator=require('gltf-validator');
(async()=>{
const dir=path.resolve(process.argv[2]), root=path.resolve('static/vendor/three');
const c=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
try{
const p=await c.newPage({viewport:{width:1580,height:830}});
p.on('pageerror',console.error);
p.on('console',m=>console.log(m.text()));
await p.route('http://localhost/**',r=>{
 const key=new URL(r.request().url()).pathname.slice(1);
 if(!key)return r.fulfill({contentType:'text/html',body:'<style>body{margin:0}</style><script type=importmap>{"imports":{"three":"/build/three.module.js"}}</script>'});
 if(key.endsWith('.js'))return r.fulfill({path:path.join(root,key),contentType:'text/javascript'});
 if(key.endsWith('.glb'))return r.fulfill({path:path.join(dir,key)});
 return r.abort()
});
await p.goto('http://localhost/');
for(const name of process.argv.slice(3)){
 const result=await validator.validateBytes(new Uint8Array(fs.readFileSync(path.join(dir,name+'.glb'))),{maxIssues:10});
 console.log(name,result.issues.numErrors,result.issues.numWarnings,result.issues.messages.slice(0,2));
 fs.writeFileSync(path.join(dir,name+'-check.json'),JSON.stringify(result,null,2));
 if(result.issues.numErrors||result.issues.numWarnings)throw Error('Revisar '+name+'-check.json');
 await p.evaluate(async name=>{
 const T=await import('three'), {GLTFLoader}=await import('/examples/jsm/loaders/GLTFLoader.js');
 const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
 const model=(await new GLTFLoader().loadAsync('/'+name+'.glb')).scene;
 const scene=new T.Scene();scene.add(model);scene.background=new T.Color(0xf3f3f4);
 scene.add(new T.HemisphereLight(0xfffaff,0xc9cad8,1.45));
 for(const [color,intensity,x,y,z] of [[0xfff2df,2.15,-3,4,4],[0xc9dfff,.72,4,2,2],[0xfff4ed,2.15,2,3,-4]]){
   const lamp=new T.DirectionalLight(color,intensity);lamp.position.set(x,y,z);scene.add(lamp);
 }
 r.setSize(1560,800);document.body.replaceChildren(r.domElement);
 r.setScissorTest(true);
 for(const [i,a] of [0,50,90,180].entries()){
 const x=[0,520,918,1178][i],w=[520,398,260,382][i];
 const box=new T.Box3().setFromObject(model);
 const center=box.getCenter(new T.Vector3());
 model.rotation.y=0; model.position.set(0,0,0);
 model.rotation.y=a*Math.PI/180;
 model.updateMatrixWorld(true);
 const b=new T.Box3().setFromObject(model,true),sz=b.getSize(new T.Vector3());
 const h=Math.max(sz.y,sz.x*800/w)*.53;
 const cam=new T.OrthographicCamera(-h*w/800,h*w/800,h,-h,.01,100);
 cam.position.copy(b.getCenter(new T.Vector3()));cam.position.z+=5;
 r.setViewport(x,0,w,800);r.setScissor(x,0,w,800);r.render(scene,cam);
 }
 },name);
 const png=await p.evaluate(()=>document.querySelector('canvas').toDataURL().split(',')[1]);
 if(!png||png.length<40000)throw Error('Render vazio');
 fs.writeFileSync(path.join(dir,name+'-views.png'),Buffer.from(png,'base64'));
 await p.evaluate(()=>document.querySelector('canvas').getContext('webgl2')?.getExtension('WEBGL_lose_context')?.loseContext());
}
}finally{await c.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
