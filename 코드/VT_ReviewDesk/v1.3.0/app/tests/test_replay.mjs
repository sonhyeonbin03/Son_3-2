import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {ReplayClock,sampleAt,viewBounds} from '../replay_component/clock.mjs';

test('elapsed time drives one monotonic sample clock even with delayed frames',()=>{
  const clock=new ReplayClock(10);clock.play(1000);
  assert.equal(clock.tick(1800),.8);assert.equal(sampleAt(clock.position,250,2500),200);
  assert.equal(clock.tick(1700),.8);
  assert.equal(clock.tick(4300),3.3);assert.equal(sampleAt(clock.position,250,2500),825);
});

test('pause and resume preserve position without counting the paused time',()=>{
  const clock=new ReplayClock(10);clock.play(0);clock.pause(1200);
  assert.equal(clock.tick(9000),1.2);clock.play(9000);
  assert.equal(clock.tick(9500),1.7);
});

test('rate changes are continuous and use the new rate after the anchor',()=>{
  const clock=new ReplayClock(10);clock.play(0);clock.rate(2,1000);
  assert.equal(clock.position,1);assert.equal(clock.tick(2000),3);
  clock.rate(.25,2000);assert.equal(clock.tick(6000),4);
});

test('seeking clamps, completion pauses, final cursor uses last existing sample',()=>{
  const clock=new ReplayClock(10);clock.seek(-9,0);assert.equal(clock.position,0);
  clock.seek(40,0);assert.equal(clock.position,10);assert.equal(sampleAt(10,250,2500),2499);
  clock.play(1000);assert.equal(clock.position,0);clock.tick(11000);
  assert.equal(clock.position,10);assert.equal(clock.playing,false);
  clock.seek(3.004,12000);assert.equal(sampleAt(clock.position,250,2500),751);
});

test('paused zoom windows remain within the ten-second record',()=>{
  assert.deepEqual(viewBounds(0,2,10),[0,2]);
  assert.deepEqual(viewBounds(10,1,10),[9,10]);
  assert.deepEqual(viewBounds(5,2,10),[4,6]);
});

test('component draws only past samples, synchronizes three cursors, and cleans up without Python calls',async()=>{
  const core=(await readFile(new URL('../replay_component/clock.mjs',import.meta.url),'utf8')).replaceAll('export ','');
  const renderer=await readFile(new URL('../replay_component/replay.js',import.meta.url),'utf8');
  const mount=(await import('data:text/javascript;base64,'+Buffer.from(core+'\n'+renderer).toString('base64'))).default;
  let now=0,nextId=1,disconnected=false;
  const queued=new Map();
  const originals={window:globalThis.window,document:globalThis.document,ResizeObserver:globalThis.ResizeObserver,
                   requestAnimationFrame:globalThis.requestAnimationFrame,cancelAnimationFrame:globalThis.cancelAnimationFrame,performance:globalThis.performance};
  const traceColors=new Set(['#087E8B','#6262B8','#B57B17','#9BA7B5']);
  class Element {
    constructor(){this.handlers=new Map();this.attributes={};this.value='';this.clientWidth=640;this.clientHeight=365;}
    addEventListener(name,handler,options){this.handlers.set(name,{handler,options});}
    emit(name,event={}){const item=this.handlers.get(name);if(item&&!item.options?.signal?.aborted)item.handler(event);}
    setAttribute(name,value){this.attributes[name]=value;}
    getBoundingClientRect(){return {left:0,top:0,width:640,height:365};}
  }
  class Canvas extends Element {
    constructor(){super();this.width=0;this.height=0;this.paths=[];this.arcs=[];this.current=[];const owner=this;
      this.context={setTransform(){},fillRect(){owner.paths=[];},clearRect(){owner.arcs=[];},fillText(){},setLineDash(){},
                    beginPath(){owner.current=[];},moveTo(x,y){owner.current.push([x,y]);},lineTo(x,y){owner.current.push([x,y]);},
                    stroke(){if(traceColors.has(this.strokeStyle))owner.paths.push([...owner.current]);},
                    arc(x,y){owner.arcs.push([x,y]);},fill(){}};}
    getContext(){return this.context;}
  }
  const wave=new Canvas(),cursor=new Canvas(),play=new Element(),reset=new Element(),full=new Element();
  const speed=new Element(),zoom=new Element(),seek=new Element(),time=new Element(),values=new Element(),plot=new Element();
  const lookup=new Map([['[data-layer=wave]',wave],['[data-layer=cursor]',cursor],['[data-action=play]',play],
                        ['[data-action=reset]',reset],['[data-action=full]',full],['[data-control=speed]',speed],
                        ['[data-control=zoom]',zoom],['[data-control=seek]',seek],['[data-output=time]',time],
                        ['[data-output=values]',values],['.replay-plot',plot]]);
  const section={querySelector:selector=>lookup.get(selector)};
  const fakeDocument=new Element();fakeDocument.hidden=false;
  globalThis.window={devicePixelRatio:1};globalThis.document=fakeDocument;
  globalThis.ResizeObserver=class{constructor(callback){this.callback=callback;}observe(){this.callback();}disconnect(){disconnected=true;}};
  globalThis.requestAnimationFrame=callback=>{const id=nextId++;queued.set(id,callback);return id;};
  globalThis.cancelAnimationFrame=id=>queued.delete(id);
  Object.defineProperty(globalThis,'performance',{configurable:true,value:{now:()=>now}});
  const step=timestamp=>{now=timestamp;const callbacks=[...queued.values()];queued.clear();callbacks.forEach(callback=>callback(timestamp));};
  let cleanup;
  try{
    cleanup=mount({parentElement:{querySelector:selector=>selector==='.replay'?section:null},
                   data:{signals:Array.from({length:3},(_,channel)=>Array.from({length:2500},(_,i)=>Math.sin(i/20+channel))),
                         mask:[true,true,true],originalMask:[true,true,true],displayableMask:[true,true,true],
                         labels:['ECG II','ECG V','PPG'],units:['mV','mV','au'],fs:250,samples:2500,duration:10},
                   setStateValue(){throw Error('playback must not call Python');},setTriggerValue(){throw Error('playback must not call Python');}});
    play.emit('click');step(2000);
    const visibleRight=55+(2/10)*(640-55-18);
    assert.ok(wave.paths.flat().every(([x])=>x<=visibleRight+1e-6),'future waveform must remain hidden');
    assert.equal(cursor.arcs.length,3);assert.equal(new Set(cursor.arcs.map(([x])=>x)).size,1);
    assert.match(time.textContent,/-8\.000/);
    play.emit('click');assert.equal(queued.size,0);const paused=time.textContent;step(8000);assert.equal(time.textContent,paused);
    seek.value='10';seek.emit('input');assert.match(values.textContent,/실제 샘플 -0\.004초/);
    assert.ok(cursor.arcs[0][0] < 640-18,'sample point belongs before the zero-second boundary');
    reset.emit('click');full.emit('click');assert.ok(wave.paths.flat().some(([x])=>x>visibleRight));
    play.emit('click');assert.ok(queued.size>0);cleanup();assert.equal(queued.size,0);assert.equal(disconnected,true);
  }finally{
    cleanup?.();
    for(const [name,value] of Object.entries(originals)){if(value===undefined)delete globalThis[name];else Object.defineProperty(globalThis,name,{configurable:true,writable:true,value});}
  }
});
