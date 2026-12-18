'use strict';
function cameraRun(){
 st={m:'movie'};
 page(`${back}
 <div class="between"><h1>Automatic EMBIO</h1><span class="pill">One report · Four steps</span></div>
 <div class="cols"><section class="box"><span class="tag">1 · Choose a recording</span>
 <h2>Analyse the same field over time</h2>
 <p>Use consecutive images from a fixed camera or one constant-rate video. Keep lighting, zoom and frame spacing constant.</p>
 <form id="form">
 ${field(0,'Numbered frames or video','.png,.bmp,.jpg,.jpeg,.tif,.tiff,.mp4,.mov,.avi',true)}
 <p id="order" class="small"></p>
 <div id="rate">${num('fps','Recorded frames per second',.01,1000,1,'any')}
 <p class="small">1 fps is the EMBIO preset. Change it for a different acquisition rate.</p></div>
 <div id="cropInfo" class="hint">The middle 70% of each dimension is analysed. For 640 × 480 PNGs, only grayscale crops are uploaded.</div>
 <details><summary>Optional calibration</summary>
 ${num('scale','Verified isotropic scale (µm/px)',.000001,10000,'','any',false)}
 <p class="small">Leave blank for motion in pixels per second.</p></details>
 <p class="small">3–200 consecutive frames · 32 MiB after preparation · 8 MiB per image · at least 96 × 96 pixels after cropping. Video limit is 16 million decoded channel pixels. Upload de-identified material only.</p>
 <button id="submit" class="primary">Run combined analysis ${arrow}</button></form>
 <div id="status" role="status"></div></section>
 <section class="box"><span class="tag">Try it first</span><h2>See the four steps</h2>
 <button class="sample" id="tryAuto"><img class="thumb" src="Samples/EMBIO.png" alt=""><span>Try a synthetic recording<span class="small">12 frames · 1 fps · Includes withheld gap scores</span></span>${arrow}</button>
 <div class="info"><strong>Preprocessing</strong><p>Correct uneven illumination and column offsets on a fixed centre crop.</p></div>
 <div class="info"><strong>Gaps</strong><p>Map bright regions and measure their area, number and size. Inspect the orange outlines.</p></div>
 <div class="info"><strong>Field texture</strong><p>Measure how local contrast and spatial patterns change, even when individual cells are unresolved.</p></div>
 <div class="info"><strong>PIV motion</strong><p>Compare consecutive frames in 48 px windows. Rejected estimates stay blank.</p></div>
 <p class="small">Automatic masks are unreviewed. These measurements do not establish cell counts or adhesion.</p>
 <button class="link" data-task="movie">Open individual RBCA tools →</button></section></div>`);
 const video=f=>/\.(mp4|mov|avi)$/i.test(f.name);
 const describe=()=>{
   const all=list(0),clip=all.some(video);
   $('#fps').disabled=clip;$('#rate').hidden=clip;
   $('#order').textContent=clip?'Timing comes from the video.':all.length?all.length+' frames · '+all[0].name+' → '+all.at(-1).name:'';
 };
 $('#f0').onchange=describe;
 async function execute(practice){
  const token=seq,form=$('#form'),demo=$('#tryAuto');
  form.inert=true;demo.disabled=true;
  try{
   let files=list(0);
   if(practice){
    const res=await fetch('Samples/EMBIO.mp4');
    if(!res.ok)throw Error('Sample unavailable. Try the downloadable ZIP.');
    files=[new File([await res.blob()],'EMBIO.mp4')];
   }
   const clip=files.some(video);
   if(clip&&files.length!==1)throw Error('Use just one clip.');
   if(!clip){
    if(files.length<3||files.length>200)throw Error('Use 3–200 frames.');
    const parts=files.map(x=>x.name.match(/^(.*?)(\d+)(\D*)$/));
    if(parts.some((p,i)=>!p||p[1]!==parts[0][1]||p[3]!==parts[0][3]||+p[2]!==+parts[0][2]+i))throw Error('Use consecutive numbered files from one recording. Check for skipped or repeated frame numbers.');
   }
   let compact=false;
   if(!clip&&files.every(f=>/\.png$/i.test(f.name))){
     const h=new DataView(await files[0].slice(0,32).arrayBuffer());
     compact=h.byteLength>=26&&h.getUint32(16)===640&&h.getUint32(20)===480&&h.getUint8(24)===8&&[0,2].includes(h.getUint8(25));
     if(compact)files=await packCrops(files,token);
   }
   if(token!==seq)return;
   if(files.reduce((n,f)=>n+f.size,0)>33554432)throw Error('Choose a shorter recording under 32 MiB after preparation.');
   st={m:'movie',files,cfg:{studio:true,input:clip?'video':'images',method:'embio',crop:70,compact,practice,fps:clip?null:$('#fps').value,scale:practice?'':$('#scale').value}};
   await run();
  }catch(e){if(token===seq)error(e.message)}
  finally{form.inert=false;demo.disabled=false}
 }
 $('#form').onsubmit=ev=>{ev.preventDefault();execute(false)};
 $('#tryAuto').onclick=()=>execute(true);
}
function embioSummary(d){
 const n=d.rows.length;
 return `<div class="box block"><div class="between"><span class="tag">Recording overview</span><span class="pill">Automatic · inspect masks</span></div>
 <div class="autoSummary">${[0,1,2].map(j=>`<div><div class="small">Median ${d.cols[j][0].toLowerCase()}</div><div class="big">${fmt(d.summary[j][2])} <small>${d.summary[j][0]?d.cols[j][1]:''}</small></div><div class="small">${d.summary[j][0]} of ${j===2?n-1:n} ${j===2?'pairs':'frames'}</div></div>`).join('')}</div>
 <p class="small">${esc(d.notes.find(t=>t.includes('gap scores,'))||'')}</p><a class="primary" download="EMBIO-report.pdf" href="data:application/pdf;base64,${d.downloads.pdf}">Combined PDF ↓</a></div>`
}