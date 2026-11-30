import './style.css';
import {Api} from './api';
import {SceneView} from './scene-view';
import {Replay} from './replay';
import {WorldBrowser} from './world-browser';
import type {Vec3, SceneRef, Scenario, RoutePlan, Status, TimelineEvent, MovementMode, CalibrationResultEvent} from './types';

document.querySelector<HTMLDivElement>('#app')!.innerHTML = `
  <header><div><span class="eyebrow">MyGI / LOCAL WORKSPACE</span><h1>场景与实机</h1></div><div class="status"><i id="status-dot"></i><span id="status">正在连接</span></div></header>
  <main>
    <nav class="workspace-tabs" aria-label="工作区"><button id="show-world" aria-pressed="true">区域地图</button><button id="show-samples" aria-pressed="false">样区与实机</button></nav>
    <section id="world-workspace" aria-label="区域地图工作区"></section>
    <div id="sample-workspace" hidden>
    <section class="toolbar"><label>演示场景<select id="scenario" aria-label="演示场景"></select></label><label>模型输入<select id="scene" aria-label="模型输入"></select></label><label>传送起点<select id="task-origin" aria-label="传送起点"><option value="">纯几何预览</option></select></label><div class="actions"><button id="observe">开始观察</button><button id="execute" class="primary" disabled>执行行走</button><button id="stop" class="danger" disabled>停止</button></div></section>
    <div id="message" role="status">启动不会控制游戏。选择场景后，可先检查模型和路线。</div>
    <section class="preview-toolbar panel"><span>演示角色：1 号位 · 主角</span><label class="inline">规划动作<select id="modes" aria-label="规划动作"><option value="walk,climb,drop,glide">步行 + 攀爬 + 下落 + 滑翔</option><option value="walk">仅步行对照</option><option value="walk,climb">步行 + 攀爬</option><option value="walk,drop">步行 + 下落</option><option value="walk,glide">步行 + 滑翔</option></select></label><label class="inline"><input id="field-trial" type="checkbox">实机试运行（步行与攀爬，核验当前场景）</label><button id="play-preview" disabled>播放模型演示</button><button id="stop-preview" disabled>停止模型播放</button><span id="preview-state">模型示意播放不操作游戏，速度不代表实机参数。</span></section>
    <section class="preview-toolbar panel"><strong>实机测量 · 1 号位主角</strong><label class="inline">测量用途<select id="calibration-purpose" aria-label="测量用途"><option value="baseline">持续前进基线</option><option value="drop">低台下落取证</option><option value="climb">短直爬取证</option></select></label><label class="inline">按 W 秒数<input id="calibration-seconds" aria-label="按 W 秒数" type="number" min="0.2" max="2" step="0.1" value="0.7" style="width:80px"></label><button id="calibrate" disabled>按当前朝向实机测量</button><span id="calibration-info">先开始观察并检查前方。测量会切 1 号位、实际持续按 W；F12 可停止。落地和动作结果需核对画面。</span></section>
    <section class="panel" style="padding:16px"><strong>实机动作观察 · 1 号位主角</strong><p>持续动作由观察者决定何时继续、暂停与结束。每次新画面可授权连续前进 8 秒，补充观察可续接；超时只松键等待，不算登顶。</p><label>本次目标<input id="supervised-objective" aria-label="实机动作目标" value="爬上面前短岩壁，翻越后站稳并向顶面走开" style="width:min(600px,90%)"></label><button id="supervise" disabled>开始动作观察</button><span id="supervised-state">先开始观察，核对角色与前方岩壁。</span><div id="supervised-controls" hidden><button id="review-frame">刷新监看帧</button><span id="review-description">尚未取得监看帧</span><div><img id="review-image" alt="实机动作监看帧" style="width:min(960px,100%);display:block"></div><label>画面判断<input id="visual-note" aria-label="画面判断" placeholder="当前动作、顶面位置与体力条情况" style="width:min(600px,90%)"></label><div><button id="supervised-forward">继续前进／攀爬</button><button id="supervised-pause">松开 W 等待</button><button id="supervised-jump">单次空格</button><button id="supervised-reached">已到目标并站稳</button><button id="supervised-not-reached">未达目标，结束观察</button></div><label>镜头水平<input id="camera-dx" aria-label="镜头水平" type="number" min="-600" max="600" value="0"></label><label>镜头垂直<input id="camera-dy" aria-label="镜头垂直" type="number" min="-400" max="400" value="0"></label><button id="supervised-camera">松键后调整镜头</button></div></section>
    <section class="workspace">
      <article class="panel"><div class="panel-heading"><h2 id="scene-title">原始场景</h2><div><label class="inline"><input type="checkbox" id="wire" disabled>线框</label><button id="top" disabled>俯视</button><button id="oblique" disabled>斜视</button><button id="landmark" disabled>近看中心</button><button id="focus-route" disabled>聚焦路线</button><button id="expand-scene" aria-pressed="false">展开场景</button></div></div><div class="scene-layers"><label class="inline">点选<select id="pick" aria-label="模型点选用途"><option value="inspect">检查物件</option><option value="start">设置起点</option><option value="goal">设置终点</option></select></label><label class="inline"><input id="layer-navigation" type="checkbox" checked>候选可走面</label><label class="inline"><input id="layer-render" type="checkbox" checked>原始白模</label><label class="inline"><input id="layer-collision" type="checkbox">碰撞网格</label><label class="inline"><input id="layer-terrain" type="checkbox" checked>地形高度参考</label><label class="inline"><input id="layer-leaves" type="checkbox">叶片网格</label><label class="inline"><input id="layer-water" type="checkbox">水面参考</label><label class="inline"><input id="layer-shadow" type="checkbox">阴影专用网格</label><label class="inline"><input id="layer-unknown" type="checkbox">标示未知</label></div><div class="model-view"><div id="scene-view" aria-label="三维场景"></div><p id="scene-empty">正在检查场景资源…</p></div><div class="panel-footer"><span id="mesh-info">等待场景</span><span class="legend">蓝：候选可走面 · 橙：起点 · 珊瑚红：终点 · 金：步行路线</span></div></article>
      <article class="panel"><div class="panel-heading"><h2>游戏画面</h2><span id="frame-info">尚未开始观察</span></div><div class="game-view"><img id="live-image" alt="游戏实时画面" hidden><p id="live-empty">点击「开始观察」连接游戏画面<br><small>观察不发送键鼠输入</small></p></div><div class="panel-footer"><span id="pose">位置与朝向尚未测量</span></div><div class="panel-footer"><span id="stamina" aria-live="polite">体力：等待观测</span></div></article>
    </section>
    <section class="panel itinerary"><h2>动作路线</h2><p>金：步行 · 橙：攀爬 · 粉：下落 · 紫：滑翔。非步行段是待校准的几何候选；球形标记仅示意运动顺序。</p><ol id="action-list"><li>点选起终点或选择上方演示场景，然后预览路线。</li></ol></section>
    <section class="panel object-inspector"><details><summary>点击模型检查物件来源</summary><pre id="object-info">点击白模或碰撞体，查看原始 CAB、PathID、实例变换及未确认项。</pre></details><details><summary id="issues-summary">样区未确认项</summary><p>橙色表示省略变换字段仍为候选；红点表示有资源或组件未解决。启用「标示未知」查看位置。未定位边界的扇区记录仍阻止完整性验收。</p><ul id="issue-list"></ul></details></section>
    <section class="route-settings panel"><div><h2>路线设置</h2><p>拖动模型旋转，滚轮缩放。可在模型上点选坐标，或直接修改 XYZ。</p><p id="pick-info">坐标系：Unity XYZ，Y 向上；实机 XZ 为视觉估计，Y 为楼层假设。</p></div><div class="coordinates"><fieldset><legend>预览起点 XYZ</legend><input id="sx" aria-label="起点 X" type="number" step="any"><input id="sy" aria-label="起点 Y" type="number" step="any"><input id="sz" aria-label="起点 Z" type="number" step="any"></fieldset><fieldset><legend>目标 XYZ</legend><input id="gx" aria-label="目标 X" type="number" step="any"><input id="gy" aria-label="目标 Y" type="number" step="any"><input id="gz" aria-label="目标 Z" type="number" step="any"></fieldset><button id="plan" class="primary">预览路线</button><span id="route-info">尚未规划</span></div></section>
    <details class="panel provenance"><summary>数据来源与执行条件</summary><p id="readiness"></p><p id="sources"></p><details id="source-details"><summary id="source-summary">来源明细</summary><ul id="source-list"></ul></details><p id="identity"></p></details>
    <section class="panel history"><div class="panel-heading"><h2>历史复核</h2><button id="refresh-runs">刷新记录</button></div><label>运行记录<select id="runs" aria-label="运行记录"><option value="">选择历史运行</option></select></label><div class="replay-body"><img id="replay-image" alt="历史游戏画面"><div><input id="replay-time" aria-label="回放进度" type="range" min="0" max="0" value="0" disabled><p id="replay-description">选择一条记录，按捕获时间检查画面与输入。回放不会执行动作。</p><p id="replay-events"></p></div></div></section>
    </div>
  </main><footer>原始资料与模型验收状态独立保留 · F12 紧急停止 · 关闭控制页面会终止当前运行</footer>`;

const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const api = new Api();
const worldBrowser = new WorldBrowser(get('world-workspace'),api);
const view = new SceneView(get('scene-view'));
const replayElement = document.createElement('div');
replayElement.style.cssText = 'height:320px;margin:16px 0';
replayElement.setAttribute('aria-label', '历史场景与轨迹');
get('replay-events').parentElement!.append(replayElement);
const replayView = new SceneView(replayElement);
const owner = crypto.randomUUID();
let scenes: SceneRef[] = [], scenarios: Scenario[] = [], current: SceneRef | undefined;
let ownedRun: string | null = null;
let status: Status | null = null;
let sceneGeneration = 0, routeGeneration = 0, planning = false;
let lastPlan:RoutePlan|null = null;
let taskPortal:number|undefined;
let origins:{id:number;name:string;areas:string[];xyz:Vec3}[]=[];
let calibrationStarting = false;
let reviewedFrame = 0, reviewUrl = '';
const modeLabels = {walk:'步行',climb:'攀爬',drop:'下落',glide:'滑翔'};
const sceneSelect = get<HTMLSelectElement>('scene'), scenarioSelect = get<HTMLSelectElement>('scenario');
const message = (text: string, error = false) => {get('message').textContent = text; get('message').classList.toggle('error', error);};
const replay = new Replay(api, get('runs'), get('replay-time'), get('replay-image'), get('replay-description'));
const active = () => ['preparing', 'ready', 'running', 'stopping'].includes(status?.status ?? '');
const coordinates = (prefix: string): Vec3 => {
  const values = ['x', 'y', 'z'].map(axis => get<HTMLInputElement>(prefix+axis).valueAsNumber);
  if (!values.every(Number.isFinite)) throw new Error('请填写完整、有限的 XYZ 坐标');
  return values as Vec3;
};
function setCoordinates(prefix: string, point: Vec3) {['x', 'y', 'z'].forEach((axis, i) => get<HTMLInputElement>(prefix+axis).value = String(point[i]));}
function reasonText(reason:string):string {
  if (reason.startsWith('omitted_rotation')) return '省略旋转：单位旋转候选';
  if (reason.startsWith('omitted_scale')) return '省略缩放：单位缩放候选';
  if (reason.startsWith('resource_unresolved')) return '资源引用未解析';
  if (reason.startsWith('resource_recipe_missing')) return '资源配方缺失，边界未知';
  if (reason.startsWith('mesh_unresolved')) return '原始网格未解析';
  if (reason.includes('unsupported_')) return '存在未支持的组件';
  if (reason.includes('extent_unknown')) return '几何范围未知';
  return reason;
}
function controls() {
  const supervising = active() && status?.kind === 'supervise' && ownedRun === status.run_id;
  get<HTMLButtonElement>('supervise').disabled = calibrationStarting || !(active() && status?.kind === 'observe' && ownedRun === status.run_id && status.pose?.x != null && status.pose.heading != null);
  get('supervised-controls').hidden = !supervising;
  if (supervising) get('supervised-state').textContent = `当前：${status?.supervision?.state ?? '准备中'} · 前进许可剩余 ${status?.supervision?.forward_seconds_left.toFixed(1) ?? '0'} 秒；等待新的画面判断。`;
  for (const name of ['forward','pause','camera','jump','reached','not-reached']) get<HTMLButtonElement>('supervised-'+name).disabled = !supervising || status?.supervision?.state === 'preparing' || name !== 'pause' && !reviewedFrame;
  get<HTMLButtonElement>('execute').disabled = active() || !current || !(lastPlan?.route.execution_accepted || lastPlan?.verification?.ready);
  get<HTMLButtonElement>('observe').disabled = !status || active() || calibrationStarting;
  const canMeasure = !calibrationStarting && status?.status === 'running' && status.kind === 'observe' && ownedRun === status.run_id && status.pose?.x != null && status.pose?.z != null && status.pose?.heading != null && (status.observation_age ?? Infinity) < 1;
  get<HTMLButtonElement>('calibrate').disabled = !canMeasure;
  for (const id of ['calibration-purpose','calibration-seconds']) get<HTMLInputElement>(id).disabled = active() && status?.kind !== 'observe' || calibrationStarting;
  get<HTMLButtonElement>('stop').disabled = !active() || !ownedRun || ownedRun !== status?.run_id;
  sceneSelect.disabled = active() || !scenes.length;
  get<HTMLSelectElement>('task-origin').disabled = active() || !current;
  get<HTMLInputElement>('field-trial').disabled = active() || planning;
  scenarioSelect.disabled = active() || !scenarios.length;
  get<HTMLButtonElement>('plan').disabled = active() || !current?.navigation_ready || planning;
  get<HTMLSelectElement>('modes').disabled = active() || planning || get<HTMLInputElement>('field-trial').checked;
  get<HTMLButtonElement>('play-preview').disabled = active() || !lastPlan?.route.segments.length;
  get<HTMLInputElement>('layer-navigation').disabled = !current?.navigation_ready;
  for (const id of ['wire', 'top', 'oblique', 'focus-route', 'landmark', 'layer-render', 'layer-collision', 'layer-terrain', 'layer-leaves', 'layer-water', 'layer-shadow', 'layer-unknown']) get<HTMLButtonElement>(id).disabled = !current;
  get<HTMLSelectElement>('pick').disabled = active() || !current;
  for (const prefix of ['s', 'g']) for (const axis of ['x', 'y', 'z']) get<HTMLInputElement>(prefix+axis).disabled = active() || !current || prefix === 's' && taskPortal != null;
}
function invalidateRoute(text = '参数已变更；请重新预览路线') {
  ++routeGeneration; planning = false;
  lastPlan = null;
  view.clearRoute();
  get('action-list').replaceChildren();
  get('route-info').textContent = text;
  controls();
}
async function loadScene(id: string) {
  const generation = ++sceneGeneration;
  const selected = scenes.find(scene => scene.id === id);
  current = undefined; taskPortal = undefined;
  invalidateRoute('模型加载中；尚未规划');
  if (!selected) return;
  for (const prefix of ['s','g']) for (const axis of ['x','y','z']) get<HTMLInputElement>(prefix+axis).value = '';
  get('scene-empty').hidden = false;
  get('scene-empty').textContent = '正在加载原始场景…';
  sceneSelect.value = id; get('scene-title').textContent = selected.title; controls();
  message('正在加载所选模型，旧路线已清除。');
  get('readiness').textContent = selected.execution_blockers.length ? `尚未具备执行条件：${selected.execution_blockers.join('；')}` : '场景与通行参数已具备执行条件；实机从新鲜定位起步。';
  get('sources').textContent = `原始渲染网格与碰撞网格分别保留；共享实例摆放。地形来自原生 TerrainData 高度采样，洞口尚未核实。叶片使用原始几何面片，当前未恢复贴图裁切，可单独隐藏。`;
  const categories = new Map<string, number>();
  for (const source of selected.sources) {const kind = /^[A-Za-z]:[\\/]/.test(source) ? 'client_source' : source.split(':', 1)[0]; categories.set(kind, (categories.get(kind) ?? 0) + 1);}
  get('source-summary').textContent = `${selected.sources.length.toLocaleString()} 条来源 · ${[...categories].map(([kind, count]) => `${kind} ${count.toLocaleString()}`).join(' / ')}`;
  get<HTMLDetailsElement>('source-details').open = false;
  get('source-list').replaceChildren();
  get('identity').textContent = `场景 ${selected.geometry_sha256.slice(0,16)} · ${selected.navigation_ready ? `导航 ${selected.navmesh_sha256.slice(0,16)}` : '导航尚未构建'} · 模型展示不等于寻路验收`;
  get('mesh-info').textContent = '正在按区块加载原始网格与实例…';
  get('object-info').textContent = '点击模型检查物件。'; get('issue-list').replaceChildren();
  try {
    const faces = await view.load(selected);
    if (generation !== sceneGeneration || faces === null) return;
    const sceneOrigins=await api.get<typeof origins>(`/api/scenes/${encodeURIComponent(id)}/origins`);
    if(generation!==sceneGeneration)return;
    current = selected;origins=sceneOrigins;
    get<HTMLSelectElement>('task-origin').replaceChildren(new Option('纯几何预览（不执行）',''),...origins.map(p=>new Option(`${p.id} ${p.name} · ${p.areas.join(' / ')}`,String(p.id))));
    get('scene-empty').hidden = true;
    view.wireframe(get<HTMLInputElement>('wire').checked);
    get('mesh-info').textContent = `${view.document!.summary?.rendered_instances ?? selected.summary.rendered_instances} 个渲染实例 · ${view.document!.summary?.meshes ?? selected.summary.meshes} 份网格 · ${faces.toLocaleString()} 三角形 · ${selected.summary.chunks} 区块`;
    if(selected.kind==='prepared_world_window')get('mesh-info').textContent+=` · 蓝框内可查询：X ${selected.bounds[0][0]}～${selected.bounds[1][0]}，Z ${selected.bounds[0][2]}～${selected.bounds[1][2]}；框外白模仅作上下文参考`;
    const issues = view.document!.issues.filter(issue => issue.in_window);
    get('issues-summary').textContent = `样区 ${issues.length} 条未确认记录 · 全扇区 ${view.document!.issues.filter(issue => !issue.extent_known).length} 条边界未明`;
    get('issue-list').replaceChildren(...issues.map(issue => {const item = document.createElement('li'); const button = document.createElement('button'); button.textContent = `实例 ${issue.instance_key} · ${issue.reasons.map(reasonText).join('；')}`; button.onclick = () => {if (issue.position) view.focusWorld(issue.position); get('object-info').textContent = JSON.stringify(issue,null,2);}; item.append(button); return item;}));
    get<HTMLSelectElement>('pick').value = selected.navigation_ready ? 'start' : 'inspect';
    view.pickSurface = selected.navigation_ready;
    get('pick-info').textContent = selected.navigation_ready ? '在蓝色可走面上依次点起点、终点，自动预览路线。橙色起点，珊瑚红色终点；拖动旋转、滚轮缩放。' : '点击白模检查来源。';
    get('route-info').textContent = selected.navigation_ready ? '候选导航：请点选起点和终点' : '场景还原待验收，尚未生成导航';
    message(selected.navigation_ready ? '模型已载入：选择传送起点，再点选终点。勾选实机试运行后重新规划，可核验步行与攀爬路线。区域模型只覆盖当前分块，跨块查询尚未接入。' : '原始模型已载入，可旋转、近看中心、切换碰撞体并点击查来源。当前为带未知项的场景还原预览。');
  } catch (error) {
    if (generation !== sceneGeneration) return;
    get('mesh-info').textContent = '模型加载失败';
    get('scene-empty').textContent = '原始场景加载失败';
    throw error;
  } finally {if (generation === sceneGeneration) controls();}
}
async function chooseScenario() {
  const scenario = scenarios.find(item => item.id === scenarioSelect.value);
  if (!scenario) return;
  await loadScene(scenario.scene_id);
  if (current?.id !== scenario.scene_id || scenarioSelect.value !== scenario.id) return;
  if (scenario.scene_geometry_sha256 && scenario.scene_geometry_sha256 !== current.geometry_sha256) throw new Error('演示所用场景版本已变更，请先复核样例。');
  get<HTMLSelectElement>('modes').value = get<HTMLInputElement>('field-trial').checked?'walk,climb':(scenario.modes ?? ['walk','climb','drop','glide']).join(',');
  taskPortal = scenario.portal_id;
  get<HTMLSelectElement>('task-origin').value=taskPortal!=null?String(taskPortal):'';
  if (taskPortal != null) get('pick-info').textContent = '起点固定为传送落地坐标；可在导航面上点选终点。';
  get<HTMLSelectElement>('pick').value = taskPortal != null ? 'goal' : 'start';
  setCoordinates('s', scenario.start); setCoordinates('g', scenario.goal); updateEndpoints();
  await plan(); view.focusRoute();
}
async function plan() {
  if (!current) return;
  const start = coordinates('s'), goal = coordinates('g');
  invalidateRoute('正在规划候选路线…');
  const id = current.id, generation = ++routeGeneration;
  planning = true; controls();
  try {
    const result = await api.post<RoutePlan>('/api/routes', {scene_id: id, start, goal, portal_id:taskPortal, field_trial:get<HTMLInputElement>('field-trial').checked, modes:get<HTMLSelectElement>('modes').value.split(',') as MovementMode[]});
    if (generation !== routeGeneration || current?.id !== id) return;
    if (!Array.isArray(result.route.segments)) throw new Error('服务仍在运行旧版导航接口，请重启 MyGI: Local console 后刷新页面。');
    setCoordinates('s',result.requested_start); updateEndpoints();
    lastPlan = result; view.drawItinerary(result.route.segments);
    const labels: Record<string,string> = {complete:'完整步行路线',conditional:'组合候选 · 运动条件待校准',endpoint_not_on_surface:'端点不在可走面',no_complete_walk_path:'没有连通步行路线',search_limit:'搜索达到预算，尚不能判定可达性',no_candidate_at_resolution:'当前搜索范围与采样下未找到组合连接'};
    get('route-info').textContent = `${labels[result.route.status] ?? result.route.status} · ${result.route.length?.toFixed(2) ?? '—'} m · 步行对照：${result.route.ground_status === 'complete' ? '可连通' : result.route.ground_status === 'no_complete_walk_path' ? '不连通' : '端点不在可走面'}`;
    if (result.route.segments.length) {
      const distance = (a:Vec3,b:Vec3) => Math.hypot(...a.map((v,i) => v-b[i]));
      get('route-info').textContent += ` · 起/终吸附 ${distance(start,result.route.points[0]).toFixed(2)} / ${distance(goal,result.route.points.at(-1)!).toFixed(2)} m`;
    }
    if (result.origin) get('route-info').textContent += ` · 传送起点 ${result.origin.portal_id} ${result.origin.name}`;
    get('action-list').replaceChildren(...result.route.segments.map((segment,index) => {
      const item = document.createElement('li');
      const button = document.createElement('button'); button.textContent = `${index+1}. ${modeLabels[segment.mode]} · ${segment.length.toFixed(2)} m`;
      button.onclick = () => view.focusWorld(segment.points[Math.floor(segment.points.length/2)]);
      const detail = document.createElement('p');
      const required = segment.requirements;
      detail.textContent = segment.mode === 'walk' ? '导航面上的步行连接。' : `高度变化 ${required.height_change.toFixed(2)} m · 水平位移 ${required.horizontal_distance.toFixed(2)} m${required.required_glide_ratio != null ? ` · 所需滑翔比 ${required.required_glide_ratio.toFixed(2)}` : ''}。${segment.conditions.join('；')}。`;
      const budget = result.budgets[index];
      if (budget) detail.textContent += ` 执行预算：${budget.max_seconds.toFixed(1)} 秒，体力 ${budget.stamina_required.toFixed(1)}；动作前检查一次体力，当前体力的 75% 不够时先回满。`;
      item.dataset.mode = segment.mode; item.append(button,detail); return item;
    }));
    if (!result.route.segments.length) {
      const item = document.createElement('li');
      item.textContent = `无完整路线，无法绘制动作线。已检查 ${result.route.search.candidates_checked} 个候选连接；状态：${result.route.status}。橙色为规划起点，珊瑚红色为目标；端点间不代表可达，当前结果不能执行。`;
      get('action-list').append(item);
    }
    message(result.verification?.ready ? '实机试运行路线已通过执行器检查。点击执行行走将传送至所选起点，执行当前预览路线。' : result.verification?.reason ? `试运行检查：${result.verification.reason}` : result.route.execution_accepted ? '路线已锁定，执行将使用当前预览的同一份动作序列。' : `暂不能执行：${result.execution_blockers.join('；')}`);
  } catch (error) {
    if (generation === routeGeneration) {get('route-info').textContent=`规划失败：${(error as Error).message}`;throw error;}
  } finally {if (generation === routeGeneration) {planning = false; controls();}}
}
const action = (id: string, fn: () => Promise<unknown>) => get(id).addEventListener('click', () => void fn().catch(error => message(error.message, true)));
action('plan', plan);
get('modes').addEventListener('change', () => invalidateRoute());
get('play-preview').addEventListener('click', () => {if (lastPlan) {view.focusRoute(); view.playPreview(lastPlan.route.segments);}});
get('stop-preview').addEventListener('click', () => view.stopPreview());
view.onPreview = index => {
  get<HTMLButtonElement>('stop-preview').disabled = index === null;
  get('preview-state').textContent = index === null ? '模型示意播放不操作游戏，速度不代表实机参数。' : `模型播放：第 ${index+1} 段 · ${modeLabels[lastPlan!.route.segments[index].mode]}（非实机）`;
  for (const [i,item] of [...get('action-list').children].entries()) item.classList.toggle('playing',i === index);
};
action('observe', async () => {
  const result = await api.post<Status>('/api/observe', {owner, command: crypto.randomUUID()});
  ownedRun = result.run_id;
  get<HTMLImageElement>('live-image').hidden = true; get('live-empty').hidden = false;
  get('frame-info').textContent = '等待本次运行画面'; get('pose').textContent = '等待本次运行的定位';
  message('正在连接只读观测，画面与定位将按同一运行记录保存。');
});
action('calibrate', async () => {
  const pose = status?.pose;
  if (calibrationStarting || status?.kind !== 'observe' || ownedRun !== status.run_id || pose?.x == null || pose.z == null || pose.heading == null) throw new Error('请先开始本页的实时观察并确认前方。');
  const seconds = get<HTMLInputElement>('calibration-seconds').valueAsNumber;
  if (!Number.isFinite(seconds) || seconds < .2 || seconds > 2) throw new Error('测量时长应在 0.2–2 秒内。');
  const purpose = get<HTMLSelectElement>('calibration-purpose').value;
  calibrationStarting = true; controls();
  try {
    await stopObservation();
    invalidateRoute('实机测量不执行左侧模型路线；当前现场未绑定该样区。');
    const result = await api.post<Status>('/api/calibrate',{owner,command:crypto.randomUUID(),expected_xz:[pose.x,pose.z],expected_heading:pose.heading,seconds,purpose});
    status = result; ownedRun = result.run_id;
    get('calibration-info').textContent = '实机测量中：正在切 1 号位并按 W；不根据预测时间认定下落或攀爬成功。';
    get('frame-info').textContent = '等待测量会话画面';
    message('已启动实机测量；切 1 号位，沿已查看的朝向持续前进。F12 或「停止」结束输入。');
  } finally {calibrationStarting = false; controls();}
});
async function stopObservation() {
  await api.post('/api/stop',{owner});
  const deadline = performance.now()+12000;
  do {
    await new Promise(resolve => window.setTimeout(resolve,100));
    status = await api.get<Status>('/api/status');
    if (performance.now() > deadline) throw new Error('观察会话尚未完成收尾。');
  } while (active());
}
action('supervise', async () => {
  const pose = status?.pose;
  if (calibrationStarting || status?.kind !== 'observe' || ownedRun !== status.run_id || pose?.x == null || pose.z == null || pose.heading == null) throw new Error('先在本页开始观察并检查前方。');
  const objective = get<HTMLInputElement>('supervised-objective').value.trim();
  if (!objective) throw new Error('请写明此次动作目标。');
  calibrationStarting = true; controls();
  try {
    await stopObservation();
    invalidateRoute('当前实机动作观察未绑定左侧模型路线。');
    const result = await api.post<Status>('/api/supervise',{owner,command:crypto.randomUUID(),expected_xz:[pose.x,pose.z],expected_heading:pose.heading,objective});
    status = result; ownedRun = result.run_id; reviewedFrame = 0;
    get<HTMLImageElement>('review-image').removeAttribute('src');
    message('动作观察已开始，尚未按 W。刷新监看帧并判断后再继续。F12 可停止。');
  } finally {calibrationStarting = false; controls();}
});
action('review-frame', async () => {
  const run = ownedRun;
  const image = await api.frame(`/api/supervise/${run}/frame`);
  if (run !== ownedRun) return;
  if (reviewUrl) URL.revokeObjectURL(reviewUrl);
  reviewUrl = URL.createObjectURL(image.blob); reviewedFrame = image.sequence;
  get<HTMLImageElement>('review-image').src = reviewUrl;
  get('review-description').textContent = `监看帧 ${reviewedFrame}；请检查后在 8 秒内提交判断，过期需刷新。`;
  controls();
});
for (const name of ['forward','pause','camera','jump','reached','not-reached']) action('supervised-'+name, async () => {
  const note = get<HTMLInputElement>('visual-note').value.trim();
  if (!note && name !== 'pause') throw new Error('先填写此次画面判断。');
  const result = await api.post<Status>('/api/supervise/decision',{owner,run_id:ownedRun,action:name.replace('-','_'),frame:reviewedFrame || 1,note:note || '观察者暂停',dx:name === 'camera' ? get<HTMLInputElement>('camera-dx').valueAsNumber : 0,dy:name === 'camera' ? get<HTMLInputElement>('camera-dy').valueAsNumber : 0});
  status = result;
  if (name !== 'pause') reviewedFrame = 0;
  controls();
});
function calibrationText(result:CalibrationResultEvent) {
  return `实机测量：持续 W ${result.held_seconds.toFixed(2)} 秒 / ${result.input_segments} 个按键区间，XZ 位移 ${result.displacement_xz.toFixed(2)} m，${result.observations} 次观测。动作及落地待画面核验；未写入正式运动参数。`;
}
action('execute', async () => {
  if (!current || !lastPlan) return;
  const result = await api.post<Status>('/api/navigate', {owner, command: crypto.randomUUID(), plan_id: lastPlan.id,verify_scene:lastPlan.field_trial});
  ownedRun = result.run_id;
});
action('stop', async () => {await api.post('/api/stop', {owner}); message('停止已请求，正在等待输入释放和记录收尾。');});
action('refresh-runs', () => replay.refresh());
get('layer-navigation').addEventListener('change', () => view.navigationLayer(get<HTMLInputElement>('layer-navigation').checked));
get('wire').addEventListener('change', () => view.wireframe(get<HTMLInputElement>('wire').checked));
get('top').addEventListener('click', () => view.top()); get('oblique').addEventListener('click', () => view.oblique());
get('focus-route').addEventListener('click', () => view.focusRoute());
get('landmark').addEventListener('click', () => view.focusLandmark());
get('expand-scene').addEventListener('click', () => {const expanded = document.querySelector('.workspace')!.classList.toggle('expanded'); get('expand-scene').textContent = expanded ? '收起场景' : '展开场景'; get('expand-scene').setAttribute('aria-pressed',String(expanded));});
for (const layer of ['render','collision','terrain','unknown','leaves','water','shadow'] as const) get('layer-'+layer).addEventListener('change', () => view.layer(layer,get<HTMLInputElement>('layer-'+layer).checked));
get('source-details').addEventListener('toggle', () => {
  if (!get<HTMLDetailsElement>('source-details').open || !current || get('source-list').childElementCount) return;
  get('source-list').replaceChildren(...current.sources.map(source => {const item = document.createElement('li'); item.textContent = source; return item;}));
});
function updateEndpoints() {
  const read = (prefix:string): Vec3 | undefined => {try {return coordinates(prefix);} catch {return undefined;}};
  view.setEndpoints(read('s'),read('g'));
}
for (const prefix of ['s', 'g']) for (const axis of ['x', 'y', 'z']) get(prefix+axis).addEventListener('input', () => {invalidateRoute(); updateEndpoints();});
scenarioSelect.addEventListener('change', () => void chooseScenario().catch(e => message(e.message, true)));
sceneSelect.addEventListener('change', () => {scenarioSelect.value='';void loadScene(sceneSelect.value).catch(e => message(e.message, true));});

function selectOrigin(id?:number) {
  const origin=origins.find(p=>p.id===id);
  taskPortal=origin?.id;
  get<HTMLSelectElement>('task-origin').value=origin?String(origin.id):'';
  invalidateRoute();
  if(origin){setCoordinates('s',origin.xyz);get<HTMLSelectElement>('pick').value='goal';}
  updateEndpoints();controls();
  get('pick-info').textContent=origin?'起点固定为所选传送落地点；请点选终点。':'纯几何预览：可点选起终点；实机任务需要明确传送起点。';
}
get<HTMLSelectElement>('task-origin').onchange=()=>selectOrigin(Number(get<HTMLSelectElement>('task-origin').value));
get<HTMLInputElement>('field-trial').onchange=()=>{
  if(get<HTMLInputElement>('field-trial').checked)get<HTMLSelectElement>('modes').value='walk,climb';
  invalidateRoute();
};
worldBrowser.onTest=async(id,portalId)=>{
  if(active())throw new Error('先停止当前实机会话，再更换测试模型。');
  get('world-workspace').hidden=true;get('sample-workspace').hidden=false;
  get('show-world').setAttribute('aria-pressed','false');get('show-samples').setAttribute('aria-pressed','true');
  scenarioSelect.value='';
  if(!scenes.some(scene=>scene.id===id)){
    scenes=await api.get<SceneRef[]>('/api/scenes');
    sceneSelect.replaceChildren(...scenes.map(scene=>new Option(scene.title,scene.id)));
  }
  await loadScene(id);
  if(current?.id!==id)return;
  selectOrigin(portalId ?? origins[0]?.id);
  get('scene-title').scrollIntoView({block:'start'});
};

function pickEndpoint(point:Vec3) {
  const select = get<HTMLSelectElement>('pick'), target = select.value;
  if (target === 'inspect' || active()) return;
  if(current?.kind==='prepared_world_window' && !point.every((value,i)=>value>=current!.bounds[0][i]&&value<=current!.bounds[1][i])){message('该点位于蓝色覆盖框外，只有白模参考、没有本块导航数据；需要相邻分块参与查询。',true);return;}
  if (target === 'start' && taskPortal != null) {message('任务起点已绑定传送落地坐标，请点选终点'); return;}
  setCoordinates(target === 'start' ? 's' : 'g', point); invalidateRoute(); updateEndpoints();
  select.value = target === 'start' || taskPortal != null ? 'goal' : 'start';
  if (target === 'goal') void plan().catch(error => message(error.message,true));
}
get('pick').addEventListener('change', () => {view.pickSurface = get<HTMLSelectElement>('pick').value !== 'inspect';});
view.onSurfacePick = point => {
  pickEndpoint(point);
  get('pick-info').textContent = `候选导航面 · XYZ ${point.map(v => v.toFixed(3)).join(', ')} · 下一次点击${get<HTMLSelectElement>('pick').value === 'goal' ? '终点' : '起点'}`;
};
view.onPick = (point, triangle, object, meshSource) => {
  pickEndpoint(point);
  get('pick-info').textContent = `${object.name} · 三角形 ${triangle} · XYZ ${point.map(v => v.toFixed(3)).join(', ')}`;
  get('object-info').textContent = JSON.stringify({名称:object.name, 层:object.layer, 实例:object.instance, 原始网格:meshSource, 资源引用:object.source, 世界变换:object.matrix, 激活状态:object.activation, 变换待确认:object.placement_uncertainty.map(reasonText)}, null, 2);
};
let replaySceneReady = false;
replay.onRun = async run => {
  replaySceneReady = false;
  replayView.clear();
  get('replay-events').textContent = '';
  if (!run) return;
  const saved = run.configuration.scene;
  if (!saved) {get('replay-events').textContent = run.kind === 'calibrate' ? '实机校准未绑定导航场景；按画面核对动作，不推断实际 Y。' : '只读观测记录未绑定场景。'; return;}
  const scene = scenes.find(item => item.id === saved.id);
  if (!scene || scene.metadata_sha256 !== saved.metadata_sha256 || scene.geometry_sha256 !== saved.geometry_sha256 || scene.navmesh_sha256 !== saved.navmesh_sha256) {
    get('replay-events').textContent = '运行对应的场景版本已不可用，保留画面与坐标，不套用其他模型。'; return;
  }
  const faces = await replayView.load(scene);
  if (faces !== null) replaySceneReady = true;
};
replay.onTimeline = (events, frame) => {
  const calibration = events.find(e => e.kind === 'calibration_result') as CalibrationResultEvent | undefined;
  if (calibration) get('replay-events').textContent = calibrationText(calibration);
  const observations = events.filter(e => e.kind === 'path_observation');
  const latest = observations.at(-1);
  if (replaySceneReady) {
    const route = events.find(e => e.kind === 'model_route');
    replayView.drawRoute(route?.points ?? route?.corners ?? [], route?.corners);
    replayView.drawTrajectory(observations.flatMap(e => e.model_ground_xyz ? [e.model_ground_xyz] : []));
    get('replay-events').textContent = latest ? `橙色轨迹：观测 XZ ${latest.actual_xz?.map(v => v.toFixed(2)).join(', ')}；模型推断 Y ${latest.model_ground_xyz?.[1]?.toFixed(2)}，非实测高度。` : `截至 ${frame.t.toFixed(2)} s 没有行走轨迹。`;
  }
};
window.addEventListener('pagehide', () => {if (active() && ownedRun === status?.run_id) void api.post('/api/stop', {owner}, true).catch(() => {});});
async function poll() {
  try {
    const before = status?.status;
    status = await api.post<Status>('/api/heartbeat', {owner});
    const labels: Record<string, string> = {idle:'待命', preparing:'准备中', ready:'已就绪', running:'运行中', stopping:'收尾中', succeeded:'已完成', failed:'失败', cancelled:'已停止'};
    get('status').textContent = labels[status.status] ?? status.status;
    get('status-dot').classList.toggle('active', status.status === 'running');
    controls();
    if (status.error && before && before !== status.status) message(status.error, status.status === 'failed');
    const pose = status.pose;
    const resource = pose?.stamina;
    const fresh = active() && (status.observation_age ?? Infinity) <= 1;
    const reasons:Record<string,string> = {arc_hidden_or_ambiguous:'条带隐藏或无法辨认',gameplay_unavailable:'非正常游玩画面',unsupported_frame:'不支持的画面比例'};
    get('stamina').textContent = !fresh ? '体力：等待新观测' : resource
      ? `体力 ${(100*resource.current/resource.maximum).toFixed(0)}% · 当前 ${resource.current.toFixed(3)} / 上限 ${resource.maximum.toFixed(3)} 参考单位 · 观测帧 ${pose!.frame}`
      : `体力：未知 · ${reasons[pose?.stamina_reason ?? ''] ?? pose?.stamina_reason ?? '等待可见条带'}`;
    if (pose) {
      const rejected = [pose.position_reason, pose.heading_reason].filter((reason): reason is string => !!reason);
      get('pose').textContent = `XZ ${pose.x?.toFixed(2) ?? '未知'}, ${pose.z?.toFixed(2) ?? '未知'} · 朝向 ${pose.heading?.toFixed(1) ?? '未知'}° · 延迟 ${((status.observation_age ?? 0)*1000).toFixed(0)} ms · Y 未测量${rejected.length ? ` · ${[...new Set(rejected)].join('；')}` : ''}`;
      get('frame-info').textContent = `定位关联画面 ${pose.frame} · ${pose.motion}`;
    }
    if (status.status === 'running') {
      get<HTMLImageElement>('live-image').src = `/api/frame?t=${Date.now()}`;
      get<HTMLImageElement>('live-image').hidden = false; get('live-empty').hidden = true;
      if (status.run_id) {
        const {events} = await api.get<{events:TimelineEvent[]}>(`/api/runs/${status.run_id}`);
        const route = events.find(e => e.kind === 'model_route');
        if (route?.corners) {
          view.drawRoute(route.points ?? route.corners, route.corners);
          view.drawTrajectory(events.flatMap(e => e.model_ground_xyz ? [e.model_ground_xyz] : []));
        }
      }
    }
    if (before && before !== status.status && !active()) {
      if (status.kind === 'supervise') get('supervised-state').textContent = `动作观察已结束：${status.error ?? '请在历史记录核对完整动作和画面判断'}。`;
      get('frame-info').textContent = '运行已结束 · 保留最后画面';
      get('pose').textContent = '实时定位已停止；请在历史记录中复核';
      if (status.kind === 'calibrate' && status.run_id) {
        const {events} = await api.get<{events:TimelineEvent[]}>(`/api/runs/${status.run_id}`);
        const result = events.find(e => e.kind === 'calibration_result') as CalibrationResultEvent | undefined;
        get('calibration-info').textContent = result ? calibrationText(result) : `实机测量未完成：${status.error ?? status.status}。已保留画面和输入记录。`;
      }
      await replay.refresh();
    }
  } catch (error) {get('stamina').textContent = '体力：连接中断'; message(`连接中断：${(error as Error).message}`, true);}
  window.setTimeout(poll, 700);
}
async function initialize() {
  await api.initialize();
  controls(); void poll();
  [scenes, scenarios] = await Promise.all([api.get<SceneRef[]>('/api/scenes'), api.get<Scenario[]>('/api/scenarios')]);
  sceneSelect.replaceChildren(...scenes.map(scene => new Option(scene.title, scene.id)));
  scenarioSelect.replaceChildren(...scenarios.map(scenario => new Option(scenario.title, scenario.id)),new Option('自由选点（所选模型）',''));
  if (!scenarios.length) scenarioSelect.replaceChildren(new Option('先检查原始场景', ''));
  if (!scenarios.length && !scenes.length) {
    sceneSelect.replaceChildren(new Option('原始场景尚未就绪', ''));
    scenarioSelect.replaceChildren(new Option('暂无可验收场景', ''));
    get('scene-empty').textContent = '原始场景尚未就绪';
    get('mesh-info').textContent = '尚无原始场景';
    get('route-info').textContent = '等待原始场景';
    get('readiness').textContent = '原始模型、实例摆放与碰撞场景尚未完成还原，暂不能规划或行走。';
    get('source-details').hidden = true;
    message('原始场景尚未就绪；当前可进行只读观察和历史画面复核。');
  }
  controls();
  await replay.refresh();
}
get('show-world').onclick = () => {
  get('world-workspace').hidden=false; get('sample-workspace').hidden=true;
  get('show-world').setAttribute('aria-pressed','true');get('show-samples').setAttribute('aria-pressed','false');
  void worldBrowser.initialize();
};
get('show-samples').onclick = () => {
  get('world-workspace').hidden=true; get('sample-workspace').hidden=false;
  get('show-world').setAttribute('aria-pressed','false');get('show-samples').setAttribute('aria-pressed','true');
  if (!current && scenes.length) void (scenarios.length?chooseScenario():loadScene(scenes[0].id)).catch(error=>message((error as Error).message,true));
};
void worldBrowser.initialize();
void initialize().catch(error => message(error.message, true));
