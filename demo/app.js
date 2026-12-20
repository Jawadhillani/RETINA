const $=s=>document.querySelector(s),time=$('#time'),cache=new Map();
let playing=false,version=0,timer;
const read=()=>({d:+$('#target').value,k:+$('#rate').value,t:+time.value,l:$('#loss').value});
function sheet(d,key,t){
 const path=d+'-'+key+'-'+(t-t%8)+'.webp';
 if(!cache.has(path)){
  const img=new Image();img.src=path;
  cache.set(path,img.decode().then(()=>img).catch(e=>{cache.delete(path);throw e}));
  if(cache.size>9)cache.delete(cache.keys().next().value);
 }
 return cache.get(path)
}
function wipe(){
 const pct=$('#wipe').value+'%';
 $('#rec').style.clipPath='inset(0 0 0 '+pct+')';$('#split').style.left=pct
}
function pause(){
 playing=false;clearTimeout(timer);$('#play').textContent='▶ Play'
}
async function render(){
 const id=++version,{d,k,t,l}=read(), keys=['source','7-'+k+'-standard','7-'+k+'-detail'];
 clearTimeout(timer);
 const rows=keys.map(run=>tracks.find(r=>r.drive===d&&r.run===run&&r.t===t));
 const {x,y}=rows[0],z=+$('#zoom').value;
 const offset=t%8*232;
 if(!playing)$('#state').textContent='Loading…';
 try{
  const images=await Promise.all(keys.map(key=>sheet(d,key,t)));
  if(id!==version)return;
  const right=l==='detail'?2:1;
  $('#src').getContext('2d').drawImage(images[0],0,-offset);
  $('#rec').getContext('2d').drawImage(images[right],0,-offset);
  $('#mode').textContent=$('#loss').selectedOptions[0].textContent;
  Object.assign($('#box').style,{left:x/768*100+'%',top:y/232*100+'%',width:Math.round(z*1.85)/768*100+'%',height:z/232*100+'%'});
  document.querySelectorAll('.zoom canvas').forEach((canvas,i)=>{
    const im=images[[0,1,2,0,right][i]];
    canvas.width=Math.round(z*1.85);canvas.height=z;
    canvas.getContext('2d').drawImage(im,x-Math.floor(canvas.width/2),offset+y-z/2,canvas.width,z,0,0,canvas.width,z)
  });
  document.querySelectorAll('.zlabel span').forEach((span,i)=>{
    span.textContent=rows[i].hit?'Hit':'Miss';span.className=rows[i].hit?'hit':''
  });
  $('#frame').textContent=(t-Number(time.min)+1)+' / '+(48-Number(time.min));
  $('#state').textContent='KITTI 00'+(d===5?'05':'01')+' · Frame '+(t+(d===1?60:0));
  $('#cursor').style.left=((t-time.min+.5)/(48-time.min)*100)+'%';
  if(playing){
    if(t%8===5&&t<45)keys.forEach(key=>sheet(d,key,t+3).catch(()=>{}));
    timer=setTimeout(()=>{time.value=t===47?time.min:t+1;render()},100)
  }
 }catch(e){if(id===version){pause();$('#state').textContent='Frame unavailable. Check the WebP files and try again.'}}
}
function update(){
 strip();
 const {d,k}=read(),seed=$('#seed').value;
 const src=results.find(r=>r.drive===d&&r.run==='source');
 const groups=['single','standard','detail'].map(loss=>{
   const rows=results.concat(controls).filter(r=>r.drive===d&&r.run.endsWith('-'+k+'-'+loss)&&(seed==='all'||r.run.startsWith(seed+'-')));
   return ['psnr','local','temporal','hits'].map(key=>rows.reduce((s,r)=>s+r[key],0)/rows.length)
 });
 const [,a,b]=groups;
 $('#heading').textContent=(d===5?'Warning sign':'Signal lamp')+' at '+(96/k)+'× reduction';
 const delta=(v,n)=> (v>0?'+':'')+v.toFixed(n);
 $('#finding').textContent='Detail weighting changed whole-frame PSNR by '+delta(b[0]-a[0],2)+' dB and localization by '+delta(100*(b[3]-a[3])/src.frames,1)+' percentage points versus standard training.';
 $('tbody').innerHTML=groups.map(([p,q,e,h],i)=>'<tr><td>'+['Framewise control','Joint · standard','Joint · detail-weighted'][i]+'</td><td>'+p.toFixed(2)+' dB</td><td>'+q.toFixed(2)+' dB</td><td>'+e.toFixed(2)+'</td><td>'+(100*h/src.frames).toFixed(1)+'%</td></tr>').join('');
 $('#reference').textContent='Source probe · '+src.hits+' of '+src.frames+' frames located. '+(seed==='all'?'Table values average seeds 7, 23 and 41.':'Seed '+seed+' selected. The replay stays on seed 7.')
}
$('#play').onclick=()=>{if(playing)return pause();playing=true;$('#play').textContent='Ⅱ Pause';render()};
$('#target').onchange=()=>{pause();time.min=read().d===5?8:0;time.value=read().d===5?36:24;update();render()};
$('#rate').onchange=()=>{update();render()};
$('#seed').onchange=update;
$('#loss').onchange=$('#zoom').onchange=render;
time.oninput=()=>{pause();render()};
$('#wipe').oninput=wipe;
document.onvisibilitychange=()=>{if(document.hidden)pause()};
function strip(){
 const {d,k}=read();
 const rows=['standard','detail'].map(loss=>tracks.filter(r=>r.drive===d&&r.run==='7-'+k+'-'+loss).sort((a,b)=>a.t-b.t));
 $('#cells').innerHTML=rows.map(row=>'<div>'+row.map(r=>'<i class="'+(r.hit?'on':'')+'"></i>').join('')+'</div>').join('');
 const changes=rows[0].filter((r,i)=>r.hit!==rows[1][i].hit);
 $('#jump').disabled=!changes.length;
 $('#jump').onclick=()=>seek((changes.find(r=>r.t>+time.value)||changes[0]).t);
 document.querySelectorAll('[data-drive]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.drive===d));
}
function seek(t){pause();time.value=t;render()}
$('#prev').onclick=()=>seek(+time.value-1);
$('#next').onclick=()=>seek(+time.value+1);
document.querySelectorAll('[data-drive]').forEach(b=>b.onclick=()=>{
 $('#target').value=b.dataset.drive;$('#target').dispatchEvent(new Event('change'));
});
document.addEventListener('keydown',e=>{
 if(e.target.closest('input,button,select,a,summary')||e.metaKey||e.ctrlKey||e.altKey)return;
 if(e.code==='Space'){e.preventDefault();$('#play').click()}
 if(e.key==='ArrowRight'||e.key==='ArrowLeft')seek(+time.value+(e.key==='ArrowRight'?1:-1))
});
wipe();update();render();
