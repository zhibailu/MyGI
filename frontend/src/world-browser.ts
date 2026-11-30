import {SceneView} from './scene-view';
import {Api} from './api';
import {MapViewport} from './map-viewport';
import type {SceneRef, Vec3, ActionSegment} from './types';

interface Block {key:string; cell:number[]; core:Vec3[]; bounds:Vec3[]; status:string; reason?:string; polygons:number}
interface Portal {id:number; name:string; areas:string[]; xyz:Vec3; block:string|null}
interface Seam {blocks:string[]; status:string; portals:number}
interface Region {id:string;title:string;scope:{block_size:number};fingerprint:string;blocks:Block[];portals:Portal[];seams:Seam[];counts:Record<string,number>;packages:number;coverage_complete:boolean;routing_ready:boolean;traversal?:{completed:boolean;blocks:Record<string,{completed:boolean}>}|null}
interface Detail {block:Block;ref:SceneRef|null;seams:{blocks:string[];status:string;portals:{xyz:Vec3}[]}[]}
interface RegionalPlan {id:string;origin:Portal|null;blocks:string[];requested_goal:Vec3;route:{status:string;length:number|null;query_ms:number;segments:ActionSegment[];search:{candidates_checked:number}}}
const statusName=(status:string)=>({built_candidate:'地面候选已生成',blocked:'缺源 / 构建受阻',connected:'接缝可通行',no_portal:'接缝无通路'}[status]??status);
const reasonName=(reason?:string)=>({missing_source_sector:'缺少原始扇区',missing_native_terrain:'缺少原生地形',unsupported_water_source:'水域来源无法解释'}[reason??'']??reason??'无');

export class WorldBrowser {
  onTest:(sceneId:string,portalId?:number)=>Promise<void>=async()=>{};
  private view:SceneView;
  private region:Region|null=null;
  private generation=0;
  private selected='';
  private selectedPortal:Portal|null=null;
  private loadController:AbortController|null=null;
  private tiles=new Map<string,SVGRectElement>();
  private initialized=false;
  private routeGeneration=0;
  private goal:Vec3=[NaN,NaN,NaN];
  private lastPlan:RegionalPlan|null=null;
  private mapViewport:MapViewport;
  constructor(private host:HTMLElement,private api:Api) {
    host.innerHTML=`<div class="world-toolbar"><label>区域地图<select id="world-region" aria-label="区域地图"></select></label><label>传送起点<select id="world-portal" aria-label="传送起点"><option value="">选择传送点</option></select></label><label>查找分块<input id="world-search" aria-label="查找分块" placeholder="编号，例如 13_-7"></label><label>当前分块<select id="world-block" aria-label="当前分块"></select></label><button id="world-refresh">刷新产物</button></div>
      <div id="world-summary" class="world-metrics" aria-live="polite"></div>
      <div class="world-layout"><aside class="panel"><div class="panel-heading"><h2>覆盖与接缝</h2><label class="inline"><input id="world-seams" type="checkbox" checked>接缝</label></div><svg id="world-map" aria-label="蒙德预处理分块覆盖图" role="group"></svg><p class="world-legend"><span class="built">■</span> 已生成地面候选　<span class="blocked">■</span> 缺源受阻　粉点：传送落地（可点击）<br>空白：不在本轮清单内 · X 向右，Z 向下</p><div class="world-capabilities"><h2>区域能力层</h2><p>正在读取能力层状态…</p><p>默认组合搜索；地面与运动连接共用区域图。离线准备和在线发现共用同一份动作缓存。</p></div></aside>
      <article class="panel"><div class="panel-heading"><h2 id="world-title">选择分块查看模型</h2><div><button id="world-top">俯视</button><button id="world-oblique">斜视</button><button id="world-focus">聚焦本块</button></div></div><div class="scene-layers"><label class="inline"><input id="world-render" type="checkbox" checked>原始白模</label><label class="inline"><input id="world-solid" type="checkbox" checked>源地形与碰撞</label><label class="inline"><input id="world-nav" type="checkbox" checked>可停留表面</label><label class="inline" style="color:#587c46"><input id="world-stand" type="checkbox" checked>站立</label><label class="inline" style="color:#817566"><input id="world-climb" type="checkbox" checked>攀附</label><label class="inline" style="color:#287dbb"><input id="world-float" type="checkbox" checked>水面漂浮</label><label class="inline" style="color:#9153bd"><input id="world-shallow" type="checkbox" checked>浅水站立</label><label class="inline"><input id="world-water" type="checkbox">水面参考</label><label class="inline"><input id="world-shadow" type="checkbox">阴影专用网格</label><label class="inline"><input id="world-wire" type="checkbox">线框</label></div><div class="world-model"><div id="world-view" aria-label="区域分块三维模型"></div><p id="world-loading">正在读取预处理清单…</p></div><div id="world-model-info" class="panel-footer" aria-live="polite"></div><div id="world-neighbors" class="world-neighbors"></div></article></div>
      <section class="panel world-detail"><h2>分块信息与来源</h2><p id="world-detail">请选择分块。</p><details><summary>检查模型物件</summary><pre id="world-object">点选模型查看来源与坐标。</pre></details></section>`;
    this.view=new SceneView(this.el('world-view'));
    this.mapViewport=new MapViewport(this.host.querySelector<SVGSVGElement>('#world-map')!);
    const portalSearch=document.createElement('label');
    portalSearch.innerHTML='查找传送点<input id="world-portal-search" aria-label="查找传送点" placeholder="名称、地区或编号">';
    this.el('world-portal').parentElement!.before(portalSearch);
    this.el<HTMLInputElement>('world-portal-search').oninput=()=>this.filterPortals();
    const browse=document.createElement('div');browse.className='world-toolbar world-browse';
    browse.innerHTML='<label>模型加载范围<select id="world-range" aria-label="模型加载范围"><option value="0">单块 · 128 米</option><option value="1">周围九块 · 384 米</option></select></label><button id="world-west">← 西</button><button id="world-north">↑ 北</button><button id="world-south">↓ 南</button><button id="world-east">东 →</button><button id="world-origin-focus">回到起点</button><button id="world-goal-focus">查看终点</button><span>左键旋转 · 右键拖动平移 · 滚轮缩放；左图点击浏览，不改变已选起点。</span>';
    this.el('world-view').parentElement!.before(browse);
    const range=this.el<HTMLSelectElement>('world-range');
    range.value=localStorage.getItem('mygi.world.browse-range')==='0'?'0':'1';
    range.onchange=()=>{localStorage.setItem('mygi.world.browse-range',range.value);void this.select(this.selected);};
    for(const [name,dx,dz] of [['west',-1,0],['north',0,-1],['south',0,1],['east',1,0]] as const){
      this.el('world-'+name).onclick=()=>{const b=this.region?.blocks.find(b=>b.key===this.selected);const next=this.region?.blocks.find(n=>b&&n.cell[0]===b.cell[0]+dx&&n.cell[1]===b.cell[1]+dz);if(next)void this.select(next.key);};
    }
    this.el('world-origin-focus').onclick=()=>{const p=this.selectedPortal??this.lastPlan?.origin;if(p?.block)void this.select(p.block,p.xyz);};
    this.el('world-goal-focus').onclick=()=>{const b=this.region?.blocks.find(b=>[0,2].every(i=>this.goal[i]>=b.core[0][i]&&this.goal[i]<b.core[1][i]));if(b)void this.select(b.key,this.goal);};
    const mapTools=document.createElement('div');mapTools.className='world-neighbors';
    mapTools.innerHTML='<button id="world-map-in" aria-label="放大覆盖图">＋</button><button id="world-map-out" aria-label="缩小覆盖图">−</button><button id="world-map-reset">全区</button><button id="world-map-current">定位浏览区</button><span>滚轮缩放 · 拖动平移</span>';
    this.host.querySelector('#world-map')!.before(mapTools);
    this.el('world-map-in').onclick=()=>this.mapViewport.zoom(.7);
    this.el('world-map-out').onclick=()=>this.mapViewport.zoom(1/.7);
    this.el('world-map-reset').onclick=()=>this.mapViewport.reset();
    this.el('world-map-current').onclick=()=>{const b=this.region?.blocks.find(b=>b.key===this.selected);if(b)this.focusMap(b);};
    const routeTools=document.createElement('div');routeTools.className='world-toolbar panel';
    routeTools.innerHTML=`<label>模型点击<select id="world-pick" aria-label="区域模型点击用途"><option value="goal">设置终点并规划</option><option value="inspect">检查物件</option></select></label><label>终点 X<input id="world-gx" aria-label="区域终点 X" type="number" step="any"></label><label>终点 Y<input id="world-gy" aria-label="区域终点 Y" type="number" step="any"></label><label>终点 Z<input id="world-gz" aria-label="区域终点 Z" type="number" step="any"></label><button id="world-plan">规划到终点</button><button id="world-route-focus">聚焦整条路线</button><p id="world-route-info" role="status">选择或自动选择传送起点，再点模型终点。默认组合步行、攀爬、下落与滑翔。</p>`;
    this.host.querySelector('.world-metrics')!.after(routeTools);
    for(const [i,a] of ['x','y','z'].entries()){
      const input=this.el<HTMLInputElement>('world-g'+a);input.step='0.01';
      input.oninput=()=>{this.goal[i]=input.valueAsNumber;};
    }
    this.el('world-plan').onclick=()=>{const p=[...this.goal] as Vec3;if(p.every(Number.isFinite))void this.planTo(p);else this.el('world-route-info').textContent='请填写完整的终点 XYZ。';};
    this.el('world-route-focus').onclick=()=>this.view.focusRoute();
    this.view.pickSurface=false;
    this.view.onPick=(xyz,triangle,object,source)=>{this.el('world-object').textContent=JSON.stringify({xyz,triangle,name:object.name,layer:object.layer,source},null,2);if(this.el<HTMLSelectElement>('world-pick').value==='goal')void this.planTo(xyz);};
    this.view.onPortalPick=id=>this.choosePortal(this.region!.portals.find(p=>p.id===id)!);
    this.el('world-top').onclick=()=>this.view.top();
    this.el('world-oblique').onclick=()=>this.view.oblique();
    this.el('world-focus').onclick=()=>this.view.oblique();
    const test=document.createElement('button');test.id='world-test';test.textContent='在寻路与实机中测试本块';test.disabled=true;
    this.el('world-model-info').after(test);
    test.onclick=()=>{test.disabled=true;void this.onTest(`mondstadt-block-${this.selected}`,this.selectedPortal?.id).catch(error=>{this.el('world-model-info').textContent=`打开失败：${(error as Error).message}`;}).finally(()=>{test.disabled=false;});};
    for (const [id,layer] of [['world-render','render'],['world-solid','terrain'],['world-water','water'],['world-shadow','shadow']] as const) this.el<HTMLInputElement>(id).onchange=()=>this.applyLayers();
    for(const mode of ['stand','climb','float','shallow'] as const)this.el<HTMLInputElement>('world-'+mode).onchange=()=>this.view.holdingLayer(mode,this.el<HTMLInputElement>('world-'+mode).checked);
    this.el<HTMLInputElement>('world-nav').onchange=()=>this.view.navigationLayer(this.el<HTMLInputElement>('world-nav').checked);
    this.el<HTMLInputElement>('world-wire').onchange=()=>this.view.wireframe(this.el<HTMLInputElement>('world-wire').checked);
    this.el<HTMLSelectElement>('world-block').onchange=()=>{void this.select(this.el<HTMLSelectElement>('world-block').value);};
    this.el<HTMLSelectElement>('world-portal').onchange=()=>{
      const p=this.region?.portals.find(p=>String(p.id)===this.el<HTMLSelectElement>('world-portal').value);
      this.choosePortal(p??null);
    };
    this.el<HTMLInputElement>('world-search').oninput=()=>this.filter();
    this.el<HTMLInputElement>('world-seams').onchange=()=>{this.el('world-seam-lines').setAttribute('visibility',this.el<HTMLInputElement>('world-seams').checked?'visible':'hidden');};
    this.el('world-refresh').onclick=()=>void this.initialize(true);
    this.el<HTMLSelectElement>('world-region').onchange=()=>void this.loadRegion(this.el<HTMLSelectElement>('world-region').value).catch(error=>{this.el('world-loading').hidden=false;this.el('world-loading').textContent=`区域加载失败：${(error as Error).message}`;});
  }
  private el<T extends HTMLElement=HTMLElement>(id:string){return this.host.querySelector<T>('#'+id)!;}
  private filterPortals(){
    const query=this.el<HTMLInputElement>('world-portal-search').value.trim().toLocaleLowerCase();
    const portals=(this.region?.portals??[]).filter(p=>p.block&&(p.id===this.selectedPortal?.id||`${p.id} ${p.name} ${p.areas.join(' ')}`.toLocaleLowerCase().includes(query)));
    this.el<HTMLSelectElement>('world-portal').replaceChildren(new Option('自动选择传送落点',''),...portals.map(p=>new Option(`${p.id} ${p.name} · ${p.areas.join(' / ')}`,String(p.id))));
    this.el<HTMLSelectElement>('world-portal').value=this.selectedPortal?String(this.selectedPortal.id):'';
  }
  private choosePortal(p:Portal|null){
    this.selectedPortal=p;this.filterPortals();this.invalidatePlan();this.drawPortals();
    if(p?.block){const b=this.region!.blocks.find(b=>b.key===p.block);if(b)this.focusMap(b);void this.select(p.block);}
  }
  private focusMap(block:Block){const blocks=this.region!.blocks;this.mapViewport.focus(block.cell[0]-Math.min(...blocks.map(b=>b.cell[0]))+.5,block.cell[1]-Math.min(...blocks.map(b=>b.cell[1]))+.5);}
  private applyLayers(){
    for(const [id,layer] of [['world-render','render'],['world-solid','terrain'],['world-water','water'],['world-shadow','shadow']] as const)this.view.layer(layer,this.el<HTMLInputElement>(id).checked);
    this.view.layer('collision',this.el<HTMLInputElement>('world-solid').checked);
    for(const mode of ['stand','climb','float','shallow'] as const)this.view.holdingLayer(mode,this.el<HTMLInputElement>('world-'+mode).checked);
    this.view.navigationLayer(this.el<HTMLInputElement>('world-nav').checked);this.view.wireframe(this.el<HTMLInputElement>('world-wire').checked);
  }
  private invalidatePlan(){
    this.lastPlan=null;
    this.routeGeneration++;this.view.clearRoute();this.view.setEndpoints(this.selectedPortal?.xyz);
    this.host.querySelector('#world-route-line')?.remove();
    this.el<HTMLButtonElement>('world-plan').disabled=false;
    this.el('world-route-info').textContent=this.selectedPortal?`已锁定传送落点 ${this.selectedPortal.id} ${this.selectedPortal.name}；点选终点后自动查询所需分块。`:'自动选择传送落点；点选终点后组合查询步行、攀爬、下落与滑翔路线。';
  }
  private drawPortals(originId=this.selectedPortal?.id){
    for(const dot of this.host.querySelectorAll<SVGCircleElement>('#world-map circle[data-portal]')){const selected=Number(dot.dataset.portal)===originId;dot.setAttribute('fill',selected?'#f59b28':'#b54191');dot.setAttribute('r',selected?'.28':'.19');}
    const bounds=this.view.document?.bounds;
    this.view.setPortals((this.region?.portals??[]).filter(p=>bounds&&[0,2].every(i=>p.xyz[i]>=bounds[0][i]&&p.xyz[i]<=bounds[1][i])),originId);
  }
  private async planTo(goal:Vec3){
    if(!this.region)return;
    this.invalidatePlan();++this.generation;this.loadController?.abort();
    // Keep picked precision for planning; formatting is only presentation.
    this.goal=[...goal];
    for(const [i,a] of ['x','y','z'].entries())this.el<HTMLInputElement>('world-g'+a).value=goal[i].toFixed(2);
    const generation=this.routeGeneration;const region=this.region.id;
    this.view.setEndpoints(this.selectedPortal?.xyz,goal);
    this.el<HTMLButtonElement>('world-plan').disabled=true;
    this.el('world-route-info').textContent='正在组合搜索步行、攀爬、下落与滑翔；缺少的连接会继续检查，不启动游戏…';
    try{
      const result=await this.api.post<RegionalPlan>(`/api/world/${region}/routes`,{goal,portal_id:this.selectedPortal?.id??null});
      if(generation!==this.routeGeneration)return;
      if(!result.route.segments.length){
        this.el('world-route-info').textContent=result.route.status==='search_limit'?'组合搜索达到本次预算，运动连接仍需续算；不能据此判定不可达。':'已检查的组合连接没有形成完整路线；不代表游戏中不可达。';
        return;
      }
      this.lastPlan=result;
      this.el('world-route-info').textContent=`路线已找到，正在拼合 ${result.blocks.length} 个分块模型…`;
      const base=`/api/world/${region}/windows/${result.blocks.join('~')}`;
      const ref=await this.json<SceneRef>(base);
      if(generation!==this.routeGeneration)return;
      const faces=await this.view.load(ref,base);
      if(generation!==this.routeGeneration||faces===null)return;
      this.view.layer('render',this.el<HTMLInputElement>('world-render').checked);this.view.layer('terrain',this.el<HTMLInputElement>('world-solid').checked);this.view.layer('water',this.el<HTMLInputElement>('world-water').checked);this.view.layer('shadow',this.el<HTMLInputElement>('world-shadow').checked);this.view.navigationLayer(this.el<HTMLInputElement>('world-nav').checked);
      this.drawPortals(result.origin?.id);this.view.setEndpoints(result.origin?.xyz,goal);this.view.drawItinerary(result.route.segments);this.view.focusRoute();
      this.el('world-loading').hidden=true;this.el('world-neighbors').replaceChildren();
      this.view.wireframe(this.el<HTMLInputElement>('world-wire').checked);
      this.el('world-title').textContent=`区域路线 · ${result.blocks.length} 个分块`;
      this.el('world-model-info').textContent=`自动拼合 ${result.blocks.join(' → ')} · ${faces.toLocaleString()} 三角形 · 粉色：传送落点，橙色：路线起点，珊瑚红色：终点，金色：步行路线。蓝框分别表示实际加载的导航覆盖。`;
      const modes={walk:'步行',climb:'攀爬',drop:'下落',glide:'滑翔'};
      const used=[...new Set(result.route.segments.map(s=>modes[s.mode]))].join('＋');
      this.el('world-route-info').textContent=`组合搜索 · ${used} · ${result.route.length!.toFixed(1)} 米 · 查询 ${(result.route.query_ms/1000).toFixed(2)} 秒 · 传送起点 ${result.origin!.id} ${result.origin!.name} · ${result.blocks.length} 块${result.route.status==='conditional'?' · 含待实机验证的动作条件':''}。`;
      this.el<HTMLButtonElement>('world-test').disabled=true;
      const ns='http://www.w3.org/2000/svg';const line=document.createElementNS(ns,'polyline');line.id='world-route-line';
      const minX=Math.min(...this.region.blocks.map(b=>b.cell[0])),minZ=Math.min(...this.region.blocks.map(b=>b.cell[1]));
      line.setAttribute('points',result.route.segments.flatMap(s=>s.points.map(p=>`${p[0]/this.region!.scope.block_size-minX},${p[2]/this.region!.scope.block_size-minZ}`)).join(' '));line.setAttribute('stroke','#123fed');line.setAttribute('stroke-width','.12');line.setAttribute('fill','none');line.setAttribute('pointer-events','none');this.el('world-map').append(line);
    }catch(error){if(generation===this.routeGeneration)this.el('world-route-info').textContent=`区域规划失败：${(error as Error).message}`;}
    finally{if(generation===this.routeGeneration)this.el<HTMLButtonElement>('world-plan').disabled=false;}
  }
  private async json<T>(url:string,signal?:AbortSignal):Promise<T>{
    const response=await fetch(url,{signal});
    if(!response.ok){let detail;try{detail=(await response.json()).detail;}catch{detail=response.statusText;}throw new Error(String(detail));}
    return response.json();
  }
  async initialize(refresh=false){
    if(this.initialized&&!refresh)return;
    this.initialized=true;
    try{
      const regions=await this.json<{id:string;title:string}[]>('/api/world/regions');
      this.el<HTMLSelectElement>('world-region').replaceChildren(...regions.map(r=>new Option(r.title,r.id)));
      if(!regions.length)throw new Error('没有区域预处理产物，请先准备区域地图。');
      await this.loadRegion(regions[0].id);
    }catch(error){this.el('world-loading').hidden=false;this.el('world-loading').textContent=(error as Error).message;}
  }
  private async loadRegion(id:string){
    this.selectedPortal=null;this.invalidatePlan();
    this.region=await this.json<Region>(`/api/world/${encodeURIComponent(id)}`);
    const r=this.region;const connected=r.seams.filter(s=>s.status==='connected').length;
    this.el('world-summary').textContent=`${r.blocks.length} 个分块 · ${r.counts.built_candidate??0} 已生成地面候选 · ${r.counts.blocked??0} 缺源受阻 · ${r.packages} 个原始扇区包 · ${connected} / ${r.seams.length} 条接缝可通行`;
    const actions=r.traversal;
    const prepared=actions?Object.values(actions.blocks).filter(b=>b.completed).length:0;
    this.host.querySelector('.world-capabilities p')!.textContent=`地面：${r.counts.built_candidate??0} / ${r.blocks.length} 块为候选。组合动作预处理：${prepared} 块完成${actions?.completed?'，本轮枚举完成':'，其余连接可继续生成'}。`;
    this.filterPortals();
    this.filter();this.drawMap();
    const key=r.blocks.some(b=>b.key===this.selected)?this.selected:r.portals.find(p=>p.id===44)?.block??r.blocks.find(b=>b.status==='built_candidate')?.key;
    if(key)await this.select(key);
  }
  private filter(){
    if(!this.region)return;
    const query=this.el<HTMLInputElement>('world-search').value.trim();
    const rows=this.region.blocks.filter(b=>!query||b.key.includes(query));
    this.el<HTMLSelectElement>('world-block').replaceChildren(...rows.map(b=>new Option(`${b.key} · ${statusName(b.status)}`,b.key)));
    if(rows.some(b=>b.key===this.selected))this.el<HTMLSelectElement>('world-block').value=this.selected;
    for(const [key,tile] of this.tiles)tile.style.opacity=!query||key.includes(query)?'1':'.15';
  }
  private drawMap(){
    const r=this.region!;const ns='http://www.w3.org/2000/svg';const svg=this.host.querySelector<SVGSVGElement>('#world-map')!;
    svg.replaceChildren();this.tiles.clear();
    const minX=Math.min(...r.blocks.map(b=>b.cell[0])),minZ=Math.min(...r.blocks.map(b=>b.cell[1]));
    const width=Math.max(...r.blocks.map(b=>b.cell[0]))-minX+1,height=Math.max(...r.blocks.map(b=>b.cell[1]))-minZ+1;
    this.mapViewport.setBounds([-1,-1,width+2,height+2]);
    for(const b of r.blocks){
      const rect=document.createElementNS(ns,'rect');rect.setAttribute('x',String(b.cell[0]-minX));rect.setAttribute('y',String(b.cell[1]-minZ));rect.setAttribute('width','.94');rect.setAttribute('height','.94');
      rect.setAttribute('fill',b.status==='built_candidate'?'#81b7a3':'#dca497');rect.setAttribute('role','button');rect.setAttribute('tabindex','0');rect.setAttribute('aria-label',`分块 ${b.key}，${statusName(b.status)}`);
      const title=document.createElementNS(ns,'title');title.textContent=`${b.key} · ${statusName(b.status)}`;rect.append(title);
      const select=()=>{void this.select(b.key);};rect.onclick=select;rect.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select();}};svg.append(rect);this.tiles.set(b.key,rect);
    }
    const seams=document.createElementNS(ns,'g');seams.id='world-seam-lines';seams.setAttribute('pointer-events','none');seams.setAttribute('visibility',this.el<HTMLInputElement>('world-seams').checked?'visible':'hidden');
    for(const s of r.seams){const [a,b]=s.blocks.map(key=>r.blocks.find(b=>b.key===key)!);if(!a||!b)continue;const line=document.createElementNS(ns,'line');for(const [attr,value] of Object.entries({x1:a.cell[0]-minX+.47,y1:a.cell[1]-minZ+.47,x2:b.cell[0]-minX+.47,y2:b.cell[1]-minZ+.47}))line.setAttribute(attr,String(value));line.setAttribute('stroke',s.status==='connected'?'#3d8276':'#b14a3e');line.setAttribute('stroke-width','.08');seams.append(line);}svg.append(seams);
    for(const p of r.portals){if(!p.block)continue;const dot=document.createElementNS(ns,'circle');dot.setAttribute('cx',String(p.xyz[0]/r.scope.block_size-minX));dot.setAttribute('cy',String(p.xyz[2]/r.scope.block_size-minZ));dot.dataset.portal=String(p.id);dot.setAttribute('r','.19');dot.setAttribute('fill','#b54191');dot.setAttribute('role','button');dot.setAttribute('tabindex','0');dot.setAttribute('aria-label',`传送起点 ${p.id} ${p.name}`);const title=document.createElementNS(ns,'title');title.textContent=`${p.id} ${p.name}`;dot.append(title);const choose=()=>this.choosePortal(p);dot.onclick=choose;dot.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();choose();}};svg.append(dot);}
  }
  private async select(key:string,focus?:Vec3){
    if(!this.region)return;
    ++this.routeGeneration;
    this.el<HTMLButtonElement>('world-plan').disabled=false;
    this.el('world-route-info').textContent=this.lastPlan?`已保留 ${this.lastPlan.route.length!.toFixed(1)} 米路线；浏览模型不会更换传送起点。`:this.selectedPortal?`起点已锁定：${this.selectedPortal.id} ${this.selectedPortal.name}。浏览目标区域后，点模型终点规划。`:'先选择传送起点，或保留自动选择；浏览目标区域后点选终点。';
    const generation=++this.generation;this.selected=key;
    this.loadController?.abort();const controller=new AbortController();this.loadController=controller;
    this.view.clear();this.el('world-loading').hidden=false;this.el('world-loading').textContent='正在加载浏览区域原始模型…';
    this.el<HTMLButtonElement>('world-test').disabled=true;
    this.el('world-detail').textContent='正在读取本块来源与接缝…';
    this.el<HTMLSelectElement>('world-portal').value=this.selectedPortal?String(this.selectedPortal.id):'';
    this.el('world-title').textContent=`蒙德 · 分块 ${key}`;this.el('world-model-info').textContent='';this.el('world-object').textContent='点选模型查看来源与坐标。';this.el('world-neighbors').replaceChildren();
    this.el<HTMLSelectElement>('world-block').value=key;
    const center=this.region.blocks.find(b=>b.key===key)!;
    const radius=Number(this.el<HTMLSelectElement>('world-range').value);
    const keys=this.region.blocks.filter(b=>b.status==='built_candidate'&&Math.abs(b.cell[0]-center.cell[0])<=radius&&Math.abs(b.cell[1]-center.cell[1])<=radius).map(b=>b.key);
    for(const [id,tile] of this.tiles){tile.setAttribute('stroke',keys.includes(id)?'#173e61':'none');tile.setAttribute('stroke-width',id===key?'.18':'.08');}
    for(const [name,dx,dz] of [['west',-1,0],['north',0,-1],['south',0,1],['east',1,0]] as const)this.el<HTMLButtonElement>('world-'+name).disabled=!this.region.blocks.some(b=>b.cell[0]===center.cell[0]+dx&&b.cell[1]===center.cell[1]+dz);
    const base=`/api/world/${encodeURIComponent(this.region.id)}/blocks/${encodeURIComponent(key)}`;
    try{
      const d=await this.json<Detail>(base,controller.signal);if(generation!==this.generation)return;
      this.el('world-detail').textContent=`分块 ${key} · ${statusName(d.block.status)} · ${reasonName(d.block.reason)} · 范围 X ${d.block.core[0][0]}～${d.block.core[1][0]}，Z ${d.block.core[0][2]}～${d.block.core[1][2]} · 源身份 ${this.region.fingerprint.slice(0,16)}。原始模型保留实例激活和变换待核实条件；地面候选不代表实机可达。`;
      for(const seam of d.seams){const neighbor=seam.blocks.find(b=>b!==key)!;const button=document.createElement('button');button.textContent=`相邻 ${neighbor} · ${statusName(seam.status)} · ${seam.portals.length} 个接口`;button.onclick=()=>{void this.select(neighbor);};this.el('world-neighbors').append(button);}
      if(!d.ref){this.el('world-loading').textContent=`本块无法加载：${reasonName(d.block.reason)}。缺口已保留，不补造模型。`;return;}
      const displayBase=keys.length>1?`/api/world/${this.region.id}/windows/${keys.join('~')}`:base;
      if(keys.length>1)this.el('world-loading').textContent=`正在拼合 ${keys.length} 个分块原始模型，首次加载较慢…`;
      const ref=keys.length>1?await this.json<SceneRef>(displayBase,controller.signal):d.ref;
      if(generation!==this.generation)return;
      const faces=await this.view.load(ref,displayBase);if(generation!==this.generation||faces===null)return;
      this.applyLayers();
      this.drawPortals(this.selectedPortal?.id??this.lastPlan?.origin?.id);
      this.view.setEndpoints(this.selectedPortal?.xyz??this.lastPlan?.origin?.xyz,this.goal.every(Number.isFinite)?this.goal:undefined);
      if(this.lastPlan)this.view.drawItinerary(this.lastPlan.route.segments);
      this.el('world-title').textContent=`蒙德 · 浏览 ${keys.length} 块 · 中心 ${key}`;
      if(focus)this.view.focusWorld(focus);
      this.el('world-loading').hidden=true;
      this.el<HTMLButtonElement>('world-test').disabled=!this.region.blocks.find(b=>b.key===key)!.polygons;
      this.el('world-test').title=this.el<HTMLButtonElement>('world-test').disabled?'本块没有地面导航多边形，不能作为寻路输入':'';
      this.el('world-model-info').textContent=`${ref.summary.rendered_instances.toLocaleString()} 个原始渲染实例 · ${faces.toLocaleString()} 三角形 · ${this.region.blocks.filter(b=>keys.includes(b.key)).reduce((sum,b)=>sum+b.polygons,0).toLocaleString()} 个导航多边形 · 浏览 ${keys.length} 块，覆盖约 ${(radius*2+1)*128} 米（边缘与缺源处除外），含跨界物体 · 绿：站立 · 橙：攀附 · 蓝：水面漂浮 · 紫：浅水站立 · 其余保留白模。${this.view.holdingStatus?.missing.length ? ` ${this.view.holdingStatus.missing.length} 块尚无新版停留面（保持白模）：${this.view.holdingStatus.missing.join('、')}` : ' 停留色面已加载'} · 色面为局部面片中心的身体检查结果，尚未证明从起点可达。`;
    }catch(error){if(generation!==this.generation)return;this.el('world-loading').textContent=`加载失败：${(error as Error).message}`;}
  }
}
