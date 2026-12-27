// JavaScript | ui-check.cjs | Node, Playwright | end-to-end smoke test
const {chromium}=require('playwright-core'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
 try{
 const p=await browser.newPage({viewport:{width:1600,height:1010}}),errors=[];
 p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)});
 p.on('console',msg=>{if(msg.type()==='error')console.log(msg.text())});
 p.on('requestfailed',req=>console.log('request failed',req.url()));
 const url=(process.env.FORGE_URL||'http://127.0.0.1:8787')+'/';
 let id=process.argv[2];
 await p.goto(url+(id?'?job='+id:''),{waitUntil:'domcontentloaded'});
 if(!id){
 await p.setInputFiles('#fileInput',process.env.FORGE_TEST_IMAGE || (()=>{throw new Error('Use FORGE_TEST_IMAGE or provide a completed job ID')})());
 const resp=p.waitForResponse(r=>r.url().endsWith('/generate/image-to-3d'));
 await p.click('#btnImageGen');id=(await (await resp).json()).job_id;
 console.log('UPLOAD',id);
 }
 const dir='outputs/'+id+'/';
 const shot=async name=>{await p.waitForTimeout(450);await p.screenshot({path:dir+name+'.png',fullPage:true})};
 try{
 await p.locator('#inspection').waitFor({state:'visible',timeout:150000});
 await shot('studio');
 console.log('loaded',await p.textContent('#statusText'));
 await p.click('#compare');await p.locator('#split').press('ArrowRight');await shot('compare');
 await p.click('[data-angle="90"]');await p.click('#rotate');
 assert.equal(await p.getAttribute('#rotate','aria-pressed'),'true');
 await p.click('#rotate');
 await p.selectOption('#variant','sling');
 await p.locator('#viewerOverlay').waitFor({state:'hidden'});
 await p.click('[data-angle="180"]');
 assert((await p.getAttribute('#downloadGlb','href')).endsWith('sling.glb'));
 await shot('back');
 for(const [mode,button] of [['text','btnTextGen'],['preset','btnPresetGen']]){
 await p.click('[data-mode="'+mode+'"]');if(mode==='text')await p.fill('#promptInput','a wooden crate');
 await p.click('#'+button);
 await p.waitForFunction(()=>document.querySelector('#statusText').textContent==='Modelo aberto.',null,{timeout:25000});
 console.log(mode,await p.getAttribute('#downloadObj','href'));
 }
 assert.equal(errors.length,0);console.log('UI PASS');
 }catch(e){console.error('status:',await p.textContent('#statusText'));await shot('failed');throw e}
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
