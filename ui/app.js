const $ = id => document.getElementById(id);
const STORE = 'quarterdeck-v1';
const PERSONA = 'Ye be a common sailor aboard a pirate sloop in the Caribbean in the year 1720. Speak plainly in period English. Admit what ye do not know; challenge false premises. This is fictional conversation.';
let messages = [], controller = null, model = 'pirate', connected = false;
let settings = {temperature:0.8, tokens:256, remember:false};
function notice(text='') { $('notice').textContent = text; }
function save() {
  try { if (settings.remember) localStorage.setItem(STORE, JSON.stringify({settings,messages})); else localStorage.removeItem(STORE); }
  catch { notice('This browser could not save the voyage. Save log still downloads a copy.'); }
}
function row(role, content, state='') {
  const el = document.createElement('article'); el.className = `message ${role} ${state}`;
  const label = document.createElement('div'); label.className='message-label'; label.textContent = role==='user' ? 'YE · A WORD FROM THE QUARTERDECK' : 'THE CAPTAIN';
  const body = document.createElement('div'); body.className='message-text'; body.textContent=content;
  el.append(label,body); $('messages').append(el); return {el,body};
}
function render() {
  $('messages').replaceChildren(); messages.forEach(m=>row(m.role,m.content,m.interrupted?'failed':''));
  $('welcome').hidden=messages.length>0;
  $('voyage-title').firstChild.textContent = messages.length ? messages[0].content.slice(0,28)+(messages[0].content.length>28?'…':'') : 'An unwritten adventure';
  $('voyage-detail').textContent=messages.length ? `${messages.filter(m=>m.role==='user').length} entries in the log` : 'A fresh page awaits';
}
function scroll() { $('deck').scrollTop=$('deck').scrollHeight; }
function busy(value) {
  $('send').hidden=value; $('stop').hidden=!value; $('prompt').disabled=value;
  document.querySelectorAll('[data-prompt]').forEach(b=>b.disabled=value);
  $('new-log').disabled=value; $('export').disabled=value;
}
function signal(ready, text) {
  connected=ready;
  for(const id of ['side-signal','dialog-signal']) $(id).className=`signal ${ready?'ready':'offline'}`;
  $('side-status').textContent=ready?'The Captain is aboard':'The Captain is ashore';
  $('connection-detail').textContent=text;
}
async function connect() {
  try {
    const r=await fetch('/api/tags',{signal:AbortSignal.timeout(5000)});
    if(!r.ok) throw new Error('The local runner did not answer.');
    const data=await r.json();
    if(!data.models?.length){ signal(false,'Runner online; no model is loaded.'); notice('The runner is online. Load your authorized Pirate weights to bring the Captain aboard.'); return; }
    model=data.models[0].name;
    $('model-label').textContent=`${model.toUpperCase()} · LOCAL MODEL`;
    signal(true,'Local runner connected. Conversation stays on this machine.'); notice();
  } catch { signal(false,'Local runner unavailable. See the setup guide.'); notice('The Captain is ashore. Start the local Pirate runner to begin a conversation.'); }
}
function resize(){const t=$('prompt');t.style.height='auto';t.style.height=Math.min(t.scrollHeight,150)+'px';}
async function send(text) {
  if(controller || !text.trim()) return;
  if(!connected){ await connect(); if(!connected) { $('prompt').value=text; resize(); return; } }
  controller=new AbortController(); busy(true); notice();
  messages.push({role:'user',content:text.trim()}); render();
  const output=row('assistant','','working'); let reply=''; let finished=false; let finishReason='';
  $('prompt').value='';resize();scroll();
  try {
    const response=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},signal:controller.signal,
      body:JSON.stringify({model,messages:[{role:'system',content:PERSONA},...messages.map(({role,content})=>({role,content}))],stream:true,
        options:{temperature:settings.temperature,top_k:50,num_predict:settings.tokens,seed:1720}})});
    if(!response.ok){const err=await response.json().catch(()=>({}));throw new Error(err.error||`The runner returned ${response.status}.`);}
    if(!response.body) throw new Error('The runner returned no response stream.');
    const reader=response.body.getReader(); const decoder=new TextDecoder(); let pending='';
    const consume=line=>{if(!line.trim())return;const packet=JSON.parse(line);if(packet.error)throw new Error(packet.error);reply+=packet.message?.content||'';output.body.textContent=reply;scroll();if(packet.done){finished=true;finishReason=packet.done_reason||'';}};
    while(true){const {value,done}=await reader.read();if(done)break;pending+=decoder.decode(value,{stream:true});const lines=pending.split('\n');pending=lines.pop();for(const line of lines)consume(line);}
    pending+=decoder.decode(); if(pending.trim()) consume(pending);
    if(!finished) throw new Error('The reply stream ended before completion.');
    if(finishReason==='length') notice('The Captain reached the reply limit. A longer reply can be selected in Ship’s particulars.');
  } catch(err) { notice(err.name==='AbortError'?'Reply stopped. The partial answer remains in your log.':err.message); }
  finally {
    output.el.classList.remove('working');
    if(reply){messages.push({role:'assistant',content:reply,...(!finished?{interrupted:true}:{})});if(!finished)output.el.classList.add('failed');}
    else output.el.remove();
    controller=null; busy(false);save();$('prompt').focus();
  }
}
$('composer').addEventListener('submit',e=>{e.preventDefault();send($('prompt').value);});
$('prompt').addEventListener('input',resize);
$('prompt').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send(e.target.value);}});
$('stop').addEventListener('click',()=>controller?.abort());
for(const b of document.querySelectorAll('[data-prompt]')) b.addEventListener('click',()=>send(b.dataset.prompt));
$('new-log').addEventListener('click',()=>{if(messages.length&&!confirm('Close this log and open a fresh page? Save log first to keep a copy.'))return;messages=[];$('prompt').value='';resize();save();render();notice();$('prompt').focus();});
$('export').addEventListener('click',()=>{
  const text=['THE QUARTERDECK · CONVERSATION LOG',`Saved ${new Date().toISOString()}`,'Fictional sailor of 1720; generated statements may be inaccurate.','',...messages.map(m=>`${m.role==='user'?'YE':'THE CAPTAIN'}${m.interrupted?' [interrupted]':''}\n${m.content}\n`)].join('\n');
  const url=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='quarterdeck-log.txt';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
for(const id of ['settings-open','settings-footer']) $(id).addEventListener('click',()=>$('settings').showModal());
$('retry').addEventListener('click',connect);
$('temperature').addEventListener('input',e=>{settings.temperature=Number(e.target.value);$('temperature-value').value=settings.temperature.toFixed(1);save();});
$('tokens').addEventListener('change',e=>{settings.tokens=Number(e.target.value);save();});
$('remember').addEventListener('change',e=>{settings.remember=e.target.checked;save();});
function menu(open){$('logbook').classList.toggle('open',open);$('scrim').hidden=!open;$('menu').setAttribute('aria-expanded',String(open));}
$('menu').addEventListener('click',()=>menu(!$('logbook').classList.contains('open')));$('scrim').addEventListener('click',()=>menu(false));
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false);});
try {const saved=JSON.parse(localStorage.getItem(STORE));if(saved?.settings?.remember){
  settings={remember:true,temperature:Number.isFinite(saved.settings.temperature)&&saved.settings.temperature>=0&&saved.settings.temperature<=1.5?saved.settings.temperature:0.8,
    tokens:[128,256,512].includes(saved.settings.tokens)?saved.settings.tokens:256};
  messages=Array.isArray(saved.messages)?saved.messages.filter(m=>m&&['user','assistant'].includes(m.role)&&typeof m.content==='string'&&m.content.length<=24000).slice(-100):[];
}}catch{}
$('temperature').value=settings.temperature;$('temperature-value').value=settings.temperature.toFixed(1);$('tokens').value=settings.tokens;$('remember').checked=settings.remember;
render();connect();
