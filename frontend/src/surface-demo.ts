import {SceneView, type RenderSegment} from './scene-view';
import type {Vec3,SceneRef} from './types';
import './surface-demo.css';

document.querySelector('#app')!.innerHTML=`<aside><small>MyGI · SURFACE GRAPH</small><h1>可复用表面连接</h1><label>已预处理区块<select id="block" disabled></select></label><p id="place">正在加载已选区块…</p><p id="stats"></p><label>点击模型设置<select id="pick"><option value="start">起点</option><option value="goal">终点</option></select></label><label>起点 XYZ<input id="start"></label><label>终点 XYZ<input id="goal"></label><div class="buttons"><button id="search">搜索组合</button><button id="random">随机一对点</button><button id="swap">交换</button></div><div class="buttons"><button id="top">俯视</button><button id="oblique">斜视</button><button id="focus">聚焦路线</button></div><label><input id="holding" type="checkbox" checked>四色停留参考</label><p id="surface-status" class="note"></p><label><input id="collision" type="checkbox">碰撞参考</label><p id="result" role="status">正在读取预处理…</p><ol id="actions"></ol><p class="note">路线：金色走路，橙色攀爬及切换，粉色下落攻击，紫色滑翔，蓝色游泳。完整计时与模型可达性分开报告。点选后会验证接入段，图断开不代表现实不可达。</p></aside><main id="view"></main>`;
const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id)! as T;
const view=new SceneView(el('view'));
type GraphInfo={identity:string;selection:string;title:string;states:number;edges:number;build_seconds:number;geometry_ready?:boolean;audit:{statuses:{complete?:number};pairs:number;query_ms:{p95:number}}|null};
let graphId='',ready=false,loadVersion=0,queryVersion=0;
const graphs=new Map<string,GraphInfo>();
function api(path:string){return `/api/surface/${path}?graph_id=${encodeURIComponent(graphId)}`;}
function inputs(enabled:boolean){for(const id of ['search','random','swap','pick','start','goal'])el<HTMLInputElement|HTMLButtonElement|HTMLSelectElement>(id).disabled=!enabled;}
inputs(false);
async function json(path:string,body?:unknown){const r=await fetch(path,body?{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)}:undefined);if(!r.ok)throw Error(await r.text());return r.json();}
function point(id:string):Vec3 {const p=el<HTMLInputElement>(id).value.split(/[,，\s]+/).map(Number);if(p.length!==3||p.some(v=>!Number.isFinite(v)))throw Error('需要三个坐标');return p as Vec3;}
function endpoints(){const read=(id:string)=>{try{return point(id);}catch{return undefined;}};view.setEndpoints(read('start'),read('goal'));}
function invalidate(){++queryVersion;view.clearRoute();el('actions').replaceChildren();el('search').removeAttribute('disabled');endpoints();}
async function search(){if(!ready)return;const version=++queryVersion;el('search').setAttribute('disabled','');el('result').textContent='正在接入预处理并搜索…';try{
  const start=point('start'),goal=point('goal');
  const r=await json(api('route'),{start,goal});
  if(version!==queryVersion)return;
  if(r.status!=='complete'){view.clearRoute();el('actions').replaceChildren();el('result').textContent=`${r.status==='graph_disconnected'?'已存图未连接这两点':r.status==='resource_disconnected'?'已存连接无法在连续体力预算内完成':'端点没有通过源世界接入检查'}；不能据此认定现实不可达。`;return;}
  const segments=r.actions.map((a:{mode:string;points:Vec3[];display_points?:Vec3[];seconds:number})=>({mode:['attach','mantle','jump'].includes(a.mode)?'climb':a.mode,points:a.display_points??a.points,corners:[a.points[0],a.points[a.points.length-1]],length:0,conditions:[],requirements:{}})) as RenderSegment[];
  view.drawItinerary(segments);view.setEndpoints(start,goal);view.focusRoute();
  el('result').textContent=`已找到 · 查询 ${(r.total_ms??r.query_ms).toFixed(1)} ms · 接入 ${r.attachment_ms.toFixed(1)} ms · 已知时间 ${r.known_seconds.toFixed(2)} 秒${r.timing_complete?'':'，另有 '+r.unknown_switches+' 段计时未完整'+(r.unknown_motion_metres>0?'（含 '+r.unknown_motion_metres.toFixed(1)+' 米下降主体）':'')}。`;
  el('actions').replaceChildren(...r.actions.map((a:{mode:string;seconds:number;unknown_phases?:number})=>{const li=document.createElement('li');li.textContent=`${({walk:'走路',climb:'攀爬',attach:'附墙',mantle:'翻顶',drop:'下落攻击',glide:'滑翔',jump:'短跳',swim:'游泳',enter_water:'入水',leave_water:'上岸'} as Record<string,string>)[a.mode]??a.mode} · ${a.unknown_phases?'计时未完整':a.seconds.toFixed(2)+' 秒'}`;return li;}));
}catch(e){if(version===queryVersion)el('result').textContent=(e as Error).message;}finally{if(version===queryVersion)el('search').removeAttribute('disabled');}}
view.onSurfacePick=p=>{const select=el<HTMLSelectElement>('pick'),target=select.value;
  if(!ready)return;
  el<HTMLInputElement>(target).value=p.map(v=>v.toFixed(9)).join(', ');invalidate();
  select.value=target==='start'?'goal':'start';
  el('result').textContent=`已设置${target==='start'?'起点（橙色）':'终点（珊瑚红）'}，${target==='start'?'请点击终点。':'正在搜索组合…'}`;
  if(target==='goal')void search();
};
view.onPick=p=>view.onSurfacePick(p);
el('search').onclick=()=>void search();el('random').onclick=()=>void random();
el('swap').onclick=()=>{const p=el<HTMLInputElement>('start').value;el<HTMLInputElement>('start').value=el<HTMLInputElement>('goal').value;el<HTMLInputElement>('goal').value=p;invalidate();void search();};
for(const id of ['start','goal'])el(id).oninput=()=>{invalidate();el('result').textContent='坐标已更新，点击搜索组合。';};
el('top').onclick=()=>view.top();el('oblique').onclick=()=>view.oblique();el('focus').onclick=()=>view.focusRoute();
el('holding').onchange=()=>view.navigationLayer(el<HTMLInputElement>('holding').checked);
el('collision').onchange=()=>view.layer('collision',el<HTMLInputElement>('collision').checked);
async function random(example=false){if(!ready)return;const version=++queryVersion;try{el('result').textContent='正在读取所选区块的端点…';const r=await json(api(example?'example':'random'));if(version!==queryVersion)return;for(const key of ['start','goal'])el<HTMLInputElement>(key).value=r[key].map((v:number)=>v.toFixed(9)).join(', ');invalidate();await search();}catch(e){if(version===queryVersion)el('result').textContent=(e as Error).message;}}
async function loadGraph(identity:string){const version=++loadVersion;++queryVersion;ready=false;inputs(false);graphId=identity;view.clear();el('actions').replaceChildren();for(const key of ['start','goal'])el<HTMLInputElement>(key).value='';el<HTMLSelectElement>('pick').value='start';el('surface-status').textContent='';el('result').textContent='正在加载区块模型与四色表面…';try{
  const info=graphs.get(identity);if(!info)throw Error('所选预处理图不存在，请刷新区块列表。');
  el('place').textContent=info.title;el('stats').textContent=`${info.states.toLocaleString()} 个状态 · ${info.edges.toLocaleString()} 条有向连接 · ${info.geometry_ready?'连接已离线验证':`候选构建 ${info.build_seconds.toFixed(1)} 秒`}`;
  if(info.audit){const a=info.audit;el('stats').textContent+=`；源表面随机 ${a.statuses.complete??0}/${a.pairs} 对连通，完整响应 P95 ${a.query_ms.p95.toFixed(0)} ms`;}
  const base=`/api/world/mondstadt/windows/${info.selection}`;const ref=await json(base) as SceneRef;if(version!==loadVersion)return;await view.load(ref,base);if(version!==loadVersion)return;
  view.navigationLayer(el<HTMLInputElement>('holding').checked);
  const holding=view.holdingStatus;
  el('surface-status').textContent=holding?.missing.length?`四色数据缺失：${holding.missing.join('、')}`:'表面：草绿＝落脚，灰褐＝攀附，蓝＝漂浮，紫＝浅水。';
  if(holding?.counts.unknown_attribute)el('surface-status').textContent+=` ${holding.counts.unknown_attribute.toLocaleString()} 片表面标签未知，未着色。`;
  ready=true;inputs(true);const url=new URL(location.href);url.searchParams.set('graph',identity);history.replaceState(null,'',url);await random(true);
}catch(e){if(version===loadVersion)el('result').textContent=(e as Error).message;}}
el('block').onchange=()=>void loadGraph(el<HTMLSelectElement>('block').value);
void (async()=>{try{const catalog=await json('/api/surface/graphs') as {default:string;graphs:GraphInfo[]};for(const info of catalog.graphs)graphs.set(info.identity,info);
  const select=el<HTMLSelectElement>('block');select.replaceChildren(...catalog.graphs.map(info=>{const option=document.createElement('option');option.value=info.identity;option.textContent=info.title;return option;}));
  const requested=new URLSearchParams(location.search).get('graph');select.value=requested&&graphs.has(requested)?requested:catalog.default;select.disabled=false;await loadGraph(select.value);
}catch(e){el('result').textContent=(e as Error).message;}})();
