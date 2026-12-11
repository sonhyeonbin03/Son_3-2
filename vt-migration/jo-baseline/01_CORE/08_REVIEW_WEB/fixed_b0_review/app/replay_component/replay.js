export default function(component) {
  const {parentElement, data} = component;
  const section = parentElement.querySelector('.replay');
  if (!section || !data || !Array.isArray(data.signals)) return;
  const clock = new ReplayClock(data.duration || 10);
  const base = section.querySelector('[data-layer=wave]');
  const overlay = section.querySelector('[data-layer=cursor]');
  const play = section.querySelector('[data-action=play]');
  const reset = section.querySelector('[data-action=reset]');
  const full = section.querySelector('[data-action=full]');
  const speed = section.querySelector('[data-control=speed]');
  const zoom = section.querySelector('[data-control=zoom]');
  const seek = section.querySelector('[data-control=seek]');
  const time = section.querySelector('[data-output=time]');
  const values = section.querySelector('[data-output=values]');
  const plot = section.querySelector('.replay-plot');
  const colors = ['#087E8B','#6262B8','#B57B17'];
  const controller = new AbortController();
  const options = {signal:controller.signal};
  let animation = null, width = 600, height = 365, span = 10, bounds = [0,10], staticKey = '';
  let scales = [], destroyed = false, fullView = false;
  const fs = Number(data.fs) || 250;
  const n = Number(data.samples) || 2500;
  const left = 55, right = 18, top = 25, bottom = 27;
  const relative = position => (position - 10).toFixed(3) + '초';
  const xAt = position => left + (position-bounds[0])/(bounds[1]-bounds[0])*(width-left-right);
  const rowHeight = () => (height-top-bottom)/3;
  const yAt = (index,value) => top + rowHeight()*index + 20 + (1-(value-scales[index][0])/(scales[index][1]-scales[index][0]))*(rowHeight()-36);
  function resizeCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetWidth=Math.round(width*dpr), targetHeight=Math.round(height*dpr);
    if(canvas.width!==targetWidth)canvas.width=targetWidth;
    if(canvas.height!==targetHeight)canvas.height=targetHeight;
    const context = canvas.getContext('2d');context.setTransform(dpr,0,0,dpr,0,0);return context;
  }
  function drawStatic() {
    bounds = viewBounds(clock.position,span,clock.duration);
    const visibleEnd=fullView?bounds[1]:Math.min(bounds[1],clock.position);
    const key = [width,height,...bounds,Math.floor(visibleEnd*fs),fullView].join('|');
    if (key === staticKey) return;
    staticKey = key;
    const context = resizeCanvas(base);
    context.fillStyle='#FFFFFF';context.fillRect(0,0,width,height);
    context.font='11px "Malgun Gothic", sans-serif';context.lineWidth=1;
    scales = data.signals.map(signal => {
      const finite = signal.filter(value=>typeof value === 'number' && Number.isFinite(value));
      let low=finite.length?Math.min(...finite):-1, high=finite.length?Math.max(...finite):1;
      const pad=Math.max((high-low)*.09,.001);return [low-pad,high+pad];
    });
    for(let index=0;index<3;index++) {
      const yTop=top+rowHeight()*index, yBottom=yTop+rowHeight()-8;
      context.fillStyle='#52667E';context.fillText(data.labels[index]+'  '+(data.units[index]||'')+(data.mask[index]?'':data.originalMask[index]?' / 이 조합에서 미사용':' / 기록·전처리 사용 불가'),left,yTop+9);
      context.strokeStyle='#E3EAF3';
      for(let tick=0;tick<=5;tick++) { const x=xAt(bounds[0]+(bounds[1]-bounds[0])*tick/5);context.beginPath();context.moveTo(x,yTop+17);context.lineTo(x,yBottom);context.stroke(); }
      context.strokeStyle='#EDF1F6';
      for(let tick=0;tick<=2;tick++){const y=yTop+20+(rowHeight()-36)*tick/2;context.beginPath();context.moveTo(left,y);context.lineTo(width-right,y);context.stroke();}
      if(!(data.displayableMask||data.originalMask)[index]) {context.fillStyle='#718198';context.fillText('표시할 원본 샘플 없음',left+20,yTop+rowHeight()/2);continue;}
      context.strokeStyle=data.mask[index]?colors[index]:'#9BA7B5';context.globalAlpha=data.mask[index]?1:.4;context.lineWidth=1.15;
      context.beginPath();let connected=false;
      const start=Math.max(0,Math.floor(bounds[0]*fs)), end=Math.min(n-1,Math.floor(visibleEnd*fs));
      for(let sample=start;sample<=end;sample++) {
        const value=data.signals[index][sample];
        if(typeof value!=='number'||!Number.isFinite(value)){connected=false;continue;}
        const x=xAt(sample/fs), y=yAt(index,value);
        if(connected)context.lineTo(x,y);else context.moveTo(x,y);connected=true;
      }
      context.stroke();context.globalAlpha=1;
    }
    context.fillStyle='#60748C';
    for(let tick=0;tick<=5;tick++){const position=bounds[0]+(bounds[1]-bounds[0])*tick/5;context.fillText((position-10).toFixed(1),xAt(position)-10,height-9);}
    if(bounds[1]>=clock.duration){context.setLineDash([3,3]);context.strokeStyle='#75869D';context.beginPath();context.moveTo(xAt(10),top);context.lineTo(xAt(10),height-bottom);context.stroke();context.setLineDash([]);context.fillText('0 경보',Math.max(left,xAt(10)-40),15);}
  }
  function writeValues(position) {
    const sample=sampleAt(position,fs,n);
    values.textContent='커서 '+relative(position)+' / 실제 샘플 '+relative(sample/fs)+'  /  '+data.labels.map((label,index)=>{
      const value=data.signals[index][sample];
      const text=!data.originalMask[index]?'기록·전처리 사용 불가':typeof value==='number'&&Number.isFinite(value)?value.toPrecision(5)+' '+(data.units[index]||''):'결측 샘플';
      return label+': '+text+(data.originalMask[index]&&!data.mask[index]?' (미사용)':'');
    }).join('  |  ');
  }
  function render() {
    drawStatic();
    const context=resizeCanvas(overlay);context.clearRect(0,0,width,height);
    const x=xAt(clock.position);context.strokeStyle='#152B45';context.lineWidth=1.4;
    context.beginPath();context.moveTo(x,top);context.lineTo(x,height-bottom);context.stroke();
    const sample=sampleAt(clock.position,fs,n);
    const sampleX=xAt(sample/fs);
    for(let index=0;index<3;index++){const value=data.signals[index][sample];if(data.originalMask[index]&&typeof value==='number'&&Number.isFinite(value)){context.fillStyle=data.mask[index]?colors[index]:'#9BA7B5';context.beginPath();context.arc(sampleX,yAt(index,value),3,0,Math.PI*2);context.fill();}}
    time.textContent=(fullView?'정지 전체 보기 / ':'')+relative(clock.position);seek.value=String(clock.position);seek.setAttribute('aria-valuetext','경보 상대 '+relative(clock.position));
    play.textContent=clock.playing?'일시정지':'재생';play.setAttribute('aria-label',clock.playing?'기록 일시정지':'기록 재생');zoom.disabled=clock.playing;
    writeValues(clock.position);
  }
  function frame(now){if(destroyed)return;clock.tick(now);render();if(clock.playing)animation=requestAnimationFrame(frame);else animation=null;}
  function pause(){clock.pause(performance.now());if(animation!==null)cancelAnimationFrame(animation);animation=null;render();}
  function toggle(){if(clock.playing){pause();return;}fullView=false;span=10;zoom.value='10';clock.play(performance.now());if(animation===null)animation=requestAnimationFrame(frame);render();}
  play.addEventListener('click',toggle,options);
  reset.addEventListener('click',()=>{pause();fullView=false;clock.seek(0,performance.now());render();},options);
  full.addEventListener('click',()=>{pause();fullView=true;span=10;zoom.value='10';staticKey='';render();},options);
  speed.addEventListener('change',()=>{clock.rate(Number(speed.value),performance.now());render();},options);
  seek.addEventListener('input',()=>{clock.seek(Number(seek.value),performance.now());render();},options);
  zoom.addEventListener('change',()=>{pause();span=Number(zoom.value);staticKey='';render();},options);
  overlay.addEventListener('keydown',event=>{
    if(event.code==='Space'){event.preventDefault();toggle();}
    else if(['ArrowLeft','ArrowRight','Home','End'].includes(event.code)){
      event.preventDefault();pause();let position=clock.position;
      if(event.code==='Home')position=0;else if(event.code==='End')position=clock.duration;else position+=(event.code==='ArrowRight'?1:-1)*(event.shiftKey?1:.1);
      clock.seek(position,performance.now());render();
    }
  },options);
  overlay.addEventListener('pointermove',event=>{if(clock.playing)return;const rect=overlay.getBoundingClientRect();const x=event.clientX-rect.left;writeValues(clamp(bounds[0]+(x-left)/(width-left-right)*(bounds[1]-bounds[0]),bounds[0],bounds[1]));},options);
  overlay.addEventListener('pointerleave',()=>writeValues(clock.position),options);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();},options);
  const observer=new ResizeObserver(()=>{width=Math.max(240,plot.clientWidth);height=plot.clientHeight;staticKey='';render();});observer.observe(plot);
  render();
  return ()=>{destroyed=true;if(animation!==null)cancelAnimationFrame(animation);observer.disconnect();controller.abort();};
}
