// Shared SVG rendering. Score detail bounds and point lookup remain pure helpers in telemetry.js.
import {nearestPoint,scoreRange} from './telemetry.js';

const frame={left:46,right:531,top:14,bottom:157,width:550,height:190};
const readable=value=>Number(value.toPrecision(7)).toString();
function svgNode(tag,attributes={},text) {
  const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [key,value] of Object.entries(attributes))node.setAttribute(key,value);
  if(text!==undefined)node.textContent=text;
  return node;
}

export class TelemetryChart {
  constructor(svg,key,{tooltip=null,rangeNote=null,xUnit='s',minimumHigh=1,
    emptyLabel='Waiting for recorded telemetry'}={}) {
    this.svg=svg;this.key=key;this.tooltip=tooltip;this.rangeNote=rangeNote;
    this.xUnit=xUnit;this.minimumHigh=minimumHigh;this.emptyLabel=emptyLabel;
    this.points=[];this.active=null;this.probe=null;
    svg.setAttribute('viewBox',`0 0 ${frame.width} ${frame.height}`);
    if(key!=='reward')return;
    svg.setAttribute('tabindex','0');
    svg.addEventListener('pointermove',event=>this.inspectPointer(event));
    svg.addEventListener('pointerleave',()=>this.clearProbe());
    svg.addEventListener('focus',()=>{if(!this.active)this.showPoint(this.points.at(-1));});
    svg.addEventListener('blur',()=>this.clearProbe());
    svg.addEventListener('keydown',event=>this.inspectKey(event));
  }

  // markers: [{x,label,color,row}] vertical reference lines; baseline: a horizontal reference value (e.g. 0).
  render(datasets,{mode='detail',xmax=null,threshold=null,startTime=null,markers=[],baseline=null}={}) {
    const selected=this.active;
    this.clearProbe();
    this.svg.replaceChildren();
    this.points=datasets.flatMap(set=>set.data.map(point=>({...point,id:set.id,label:set.label,color:set.color})))
      .sort((a,b)=>a.x-b.x);
    const values=this.points.map(point=>point.y);
    this.xmax=Math.max(1,Number.isFinite(xmax)?xmax:0,...this.points.map(point=>point.x));
    this.range=this.key==='reward'?scoreRange(values,mode):{
      low:this.key==='coverage'?0:Math.min(0,...values),
      high:this.key==='coverage'?100:Math.max(this.minimumHigh,...values)
    };
    this.drawAxes();
    if(this.key==='coverage'&&Number.isFinite(threshold)) {
      const y=this.y(threshold);
      this.svg.append(svgNode('line',{x1:frame.left,x2:frame.right,y1:y,y2:y,
        stroke:'#d7c778','stroke-dasharray':'5 4','data-coverage-target':threshold}));
      this.svg.append(svgNode('text',{x:frame.right-3,y:Math.max(frame.top+10,y-4),
        fill:'#d7c778','text-anchor':'end','font-size':10},`Target ${threshold.toFixed(1)}%`));
    }
    if(this.key==='coverage'&&Number.isFinite(startTime)) {
      const x=this.x(startTime);
      this.svg.append(svgNode('line',{x1:x,x2:x,y1:frame.top,y2:frame.bottom,
        stroke:'#a0a8af','stroke-dasharray':'3 5','data-visit-start':startTime}));
      this.svg.append(svgNode('text',{x:Math.min(x+3,frame.right-70),y:frame.bottom-6,
        fill:'#a0a8af','font-size':9},'Visit started'));
    }
    if(Number.isFinite(baseline)&&baseline>=this.range.low&&baseline<=this.range.high) {
      const y=this.y(baseline);
      this.svg.append(svgNode('line',{x1:frame.left,x2:frame.right,y1:y,y2:y,
        stroke:'#6d767e','stroke-dasharray':'4 4','data-baseline':baseline}));
    }
    for(const marker of markers) {
      if(!Number.isFinite(marker.x))continue;
      const x=this.x(marker.x),color=marker.color||'#a0a8af';
      this.svg.append(svgNode('line',{x1:x,x2:x,y1:frame.top,y2:frame.bottom,
        stroke:color,'stroke-dasharray':'2 4',opacity:.85,'data-marker':marker.x}));
      // Labels of coinciding markers stack in rows instead of overlapping.
      if(marker.label)this.svg.append(svgNode('text',{x:Math.min(x+3,frame.right-60),y:frame.top+10+11*(marker.row||0),
        fill:color,'font-size':9},marker.label));
    }
    const clip=svgNode('clipPath',{id:this.svg.id+'-clip'});
    clip.append(svgNode('rect',{x:frame.left,y:frame.top,width:485,height:143}));
    const definitions=svgNode('defs');definitions.append(clip);this.svg.append(definitions);
    for(const set of datasets)this.drawSeries(set);
    if(this.key==='reward') {
      let clipped=0;
      this.points.forEach((point,index)=>{
        if(point.y>=this.range.low&&point.y<=this.range.high)return;
        clipped++;
        const above=point.y>this.range.high,x=this.x(point.x),y=above?frame.top:frame.bottom;
        const base=y+(above?8:-8);
        const marker=svgNode('path',{
          d:`M${x},${y}L${x-5},${base}L${x+5},${base}Z`,fill:point.color,
          class:'ja-score-peak','data-score-point':index,'aria-label':this.pointLabel(point)
        });
        marker.append(svgNode('title',{},this.pointLabel(point)));
        this.svg.append(marker);
      });
      if(this.rangeNote)this.rangeNote.textContent=mode==='full'?'Full range · all peaks':
        `Detail range · −20 to +20${clipped?' · ▲ '+clipped+' outside range':''}`;
    }
    if(!this.points.length)this.svg.append(svgNode('text',{
      x:285,y:85,fill:'#818b94','text-anchor':'middle','font-size':12
    },this.emptyLabel));
    if(selected)this.showPoint(this.points.find(point=>point.id===selected.id&&point.step===selected.step));
  }

  x(time){return frame.left+time/this.xmax*(frame.right-frame.left);}
  y(value){return frame.bottom-(value-this.range.low)/(this.range.high-this.range.low)*(frame.bottom-frame.top);}

  drawAxes() {
    const intervals=this.range.detail?4:3;
    for(let index=0;index<=intervals;index++) {
      const value=this.range.low+(this.range.high-this.range.low)*index/intervals,y=this.y(value);
      const label=this.key==='reward'?
        (Math.abs(value)>9999?value.toExponential(1):Number(value.toFixed(2)).toString()):
        this.minimumHigh<1?Number(value.toPrecision(3)).toString():value.toFixed(Math.abs(value)>100?0:1);
      this.svg.append(svgNode('line',{x1:frame.left,x2:frame.right,y1:y,y2:y,stroke:'#2b3035'}));
      this.svg.append(svgNode('text',{
        x:38,y:y+4,fill:'#a0a8af','text-anchor':'end','font-size':10
      },label));
    }
    for(const [x,label] of [[frame.left,'0 '+this.xUnit],[frame.right,this.xmax.toFixed(1)+' '+this.xUnit]])
      this.svg.append(svgNode('text',{
        x,y:181,fill:'#a0a8af','text-anchor':x===frame.left?'start':'end','font-size':10
      },label));
  }

  drawSeries(set) {
    let path='',previous=null,markers=0;
    for(const point of set.data) {
      const boundary=this.key==='coverage'&&previous&&previous.cycle!==point.cycle;
      path+=(previous&&!boundary&&!point.breakBefore?'L':'M')+this.x(point.x).toFixed(2)+','+this.y(point.y).toFixed(2);
      if(boundary&&markers++<35) {
        this.svg.append(svgNode('line',{
          x1:this.x(point.x),x2:this.x(point.x),y1:frame.top,y2:frame.bottom,
          stroke:set.color,'stroke-dasharray':'3 5',opacity:.4
        }));
        this.svg.append(svgNode('text',{
          x:this.x(point.x)+3,y:23+(markers%2)*11,fill:set.color,'font-size':9
        },'C'+point.cycle));
      }
      previous=point;
    }
    // Optional per-series styling; series without it keep the shared 2 px solid line.
    const style=set.opacity!==undefined?{opacity:set.opacity}:{};
    this.svg.append(svgNode('path',{
      d:path,fill:'none',stroke:set.color,'stroke-width':set.width??2,'stroke-linejoin':'round',
      'clip-path':`url(#${this.svg.id}-clip)`,...style
    }));
    if(set.data.length===1)this.svg.append(svgNode('circle',{
      cx:this.x(set.data[0].x),cy:this.y(set.data[0].y),r:3,fill:set.color,
      'clip-path':`url(#${this.svg.id}-clip)`
    }));
  }

  pointLabel(point) {
    const outside=point.y<this.range.low||point.y>this.range.high;
    return `${point.label} · Step ${point.step} · ${readable(point.x)} s · ${readable(point.y)} pts`+
      (outside?' · outside detail range':'');
  }

  inspectPointer(event) {
    const marker=event.target.closest('[data-score-point]');
    if(marker){this.showPoint(this.points[Number(marker.dataset.scorePoint)]);return;}
    const transform=this.svg.getScreenCTM();
    if(!transform)return;
    const cursor=this.svg.createSVGPoint();cursor.x=event.clientX;cursor.y=event.clientY;
    const local=cursor.matrixTransform(transform.inverse());
    if(local.x<frame.left||local.x>frame.right||local.y<frame.top||local.y>frame.bottom) {
      this.clearProbe();return;
    }
    const time=(local.x-frame.left)/(frame.right-frame.left)*this.xmax;
    this.showPoint(nearestPoint(this.points,time));
  }

  inspectKey(event) {
    if(event.key==='Escape'){this.clearProbe();return;}
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)||!this.points.length)return;
    event.preventDefault();
    let index=this.active?this.points.findIndex(p=>p.id===this.active.id&&p.step===this.active.step):0;
    if(event.key==='Home')index=0;
    else if(event.key==='End')index=this.points.length-1;
    else index+=event.key==='ArrowLeft'?-1:1;
    this.showPoint(this.points[Math.max(0,Math.min(this.points.length-1,index))]);
  }

  showPoint(point) {
    this.clearProbe();
    if(!point||!this.tooltip)return;
    this.active={id:point.id,step:point.step};
    const x=this.x(point.x),y=Math.max(frame.top,Math.min(frame.bottom,this.y(point.y)));
    this.probe=svgNode('g',{'pointer-events':'none'});
    this.probe.append(svgNode('line',{
      x1:x,x2:x,y1:frame.top,y2:frame.bottom,stroke:point.color,'stroke-dasharray':'3 4',opacity:.6
    }),svgNode('circle',{cx:x,cy:y,r:3.5,fill:point.color,stroke:'#101518','stroke-width':1}));
    this.svg.append(this.probe);
    this.tooltip.textContent=this.pointLabel(point);this.tooltip.hidden=false;
    const width=this.svg.parentElement.clientWidth;
    this.tooltip.style.left=Math.max(0,Math.min(width-this.tooltip.offsetWidth,x/frame.width*width-80))+'px';
  }

  clearProbe() {
    this.active=null;this.probe?.remove();this.probe=null;
    if(this.tooltip)this.tooltip.hidden=true;
  }
}
