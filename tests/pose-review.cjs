// JavaScript | pose-review.cjs | browser regression renders for Forge3D
const {chromium}=require('playwright-core'), assert=require('node:assert/strict'),fs=require('node:fs');
(async()=>{
 const id=process.argv[2],out='outputs/'+id+'/';
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
 try{
 const p=await browser.newPage({viewport:{width:850,height:1080}}),errors=[];
 p.on('pageerror',err=>errors.push(err.message));
 await p.goto(process.env.FORGE_URL+'/?job='+id+'&move=respirando');
 await p.locator('#motions').waitFor({state:'visible',timeout:45000});
 assert.equal(await p.locator('#clip').evaluate(el=>el.selectedOptions[0].text),'Respirar');
 await p.waitForFunction(()=>+document.querySelector('#scrub').value>.05);
 for(const [action,t,prefix] of [['Em guarda',.34,'guard'],['Agachar',1.3,'crouch'],['Respirar',.65,'breath']]){
  await p.fill('#motionPrompt',action);await p.click('#applyMotion');
  await p.locator('#scrub').evaluate((el,v)=>{el.value=v;el.dispatchEvent(new Event('input'))},t);
  assert.equal(await p.locator('#clip').evaluate(el=>el.selectedOptions[0].text.split(' · ')[0]),action);
  for(const angle of [0,90]){
   await p.click('[data-angle="'+angle+'"]');
   await p.waitForTimeout(500);
   await p.locator('#viewer').screenshot({path:out+prefix+angle+'.png'});
  }
  console.log(action,await p.inputValue('#scrub'),await p.textContent('#motionInfo'));
 }
 assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
