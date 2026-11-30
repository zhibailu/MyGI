import * as THREE from 'three';
import {Line2} from 'three/addons/lines/Line2.js';
import {LineGeometry} from 'three/addons/lines/LineGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import type {SceneRef, Vec3, SceneObject, SceneDocument, SceneDisplay, ActionSegment} from './types';

export const actionColors = {walk:'#ffd66b', climb:'#ffad45', drop:'#fa7185', glide:'#ba91ff', swim:'#29c9ff', enter_water:'#29c9ff', leave_water:'#29c9ff'};
export type RenderSegment = Omit<ActionSegment,'mode'> & {mode:keyof typeof actionColors};

export class SceneView {
  private renderer = new THREE.WebGLRenderer({antialias: true});
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(45, 1, .05, 10000);
  private controls: OrbitControls;
  private model = new THREE.Group();
  private geometries = new Map<string, THREE.BufferGeometry>();
  private materials: THREE.MeshStandardMaterial[] = [];
  private textures = new Map<string, THREE.Texture>();
  displayStatus: SceneDisplay['coverage'] | null = null;
  private abort: AbortController | null = null;
  private unknowns = new THREE.Group();
  private selection = new THREE.Box3Helper(new THREE.Box3(), 0xffc17a);
  private layerState = {render:true, collision:false, terrain:true, unknown:false, leaves:false, water:false, shadow:false};
  private coverage = new THREE.Group();
  private portals = new THREE.Group();
  onPortalPick:(id:number)=>void=()=>{};
  document: SceneDocument | null = null;
  private route = new THREE.Group();
  private previewMarker = new THREE.Mesh(new THREE.SphereGeometry(.5,16,12), new THREE.MeshBasicMaterial({color:0xffffff,depthTest:false}));
  private preview: {segments:RenderSegment[]; segment:number; edge:number; fraction:number; last:number} | null = null;
  onPreview: (segment:number|null) => void = () => {};
  private trajectory = new THREE.Group();
  private navigation = new THREE.Group();
  private endpoints = new THREE.Group();
  private navigationVisible = true;
  private holdingVisible = {stand:true,climb:true,float:true,shallow:true};
  holdingStatus: {missing:string[];counts:Record<string,number>} | null = null;
  pickSurface = true;
  onSurfacePick: (point: Vec3) => void = () => {};
  private center = new THREE.Vector3();
  private extent = 100;
  private generation = 0;
  private ray = new THREE.Raycaster();
  private pointerDown = [0, 0];
  onPick: (point: Vec3, triangle: number, object: SceneObject, meshSource: Record<string, unknown>) => void = () => {};

  constructor(private element: HTMLElement) {
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor('#18212b');
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    element.append(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x70849d, 1.2));
    const light = new THREE.DirectionalLight(0xffffff, 2.2); light.position.set(-50, 90, 40); this.scene.add(light);
    this.scene.add(this.model); this.scene.add(this.unknowns);
    this.selection.visible = false; this.scene.add(this.selection);
    this.scene.add(this.coverage,this.portals);
    this.scene.add(this.route);
    this.previewMarker.visible = false; this.previewMarker.renderOrder = 5; this.scene.add(this.previewMarker);
    this.scene.add(this.trajectory, this.navigation, this.endpoints);
    this.renderer.domElement.addEventListener('pointerdown', e => this.pointerDown = [e.clientX, e.clientY]);
    this.renderer.domElement.addEventListener('pointerup', e => {
      if (e.button !== 0 || !this.model.children.length || Math.hypot(e.clientX-this.pointerDown[0], e.clientY-this.pointerDown[1]) > 4) return;
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.ray.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1, -(e.clientY-rect.top)/rect.height*2+1), this.camera);
      const portal=this.ray.intersectObjects(this.portals.children)[0];
      if(portal){this.onPortalPick(portal.object.userData.portal);return;}
      // Route endpoints belong to physical surfaces. Decorative grass, effects
      // and render proxies can sit above them without providing any support.
      // Display-layer visibility must not change the physical point selected.
      const visible = this.model.children.filter(child => this.pickSurface
        ? child.userData.layer === 'terrain' || child.userData.layer === 'collision'
        : child.visible);
      if (this.pickSurface && this.navigation.visible) visible.push(...this.navigation.children);
      const hit = this.ray.intersectObjects(visible)[0];
      if (hit?.object.userData.navigation) {
        const point = hit.point.clone().add(this.center); point.y -= hit.object.userData.surfaceOffset ?? .08;
        this.selection.visible = false; this.onSurfacePick(point.toArray() as Vec3); return;
      }
      if (hit && hit.object.userData.records) {
        const record = hit.object.userData.records[hit.instanceId ?? 0] as SceneObject;
        const box = new THREE.Box3(new THREE.Vector3().fromArray(record.bounds[0]).sub(this.center), new THREE.Vector3().fromArray(record.bounds[1]).sub(this.center));
        this.selection.box.copy(box); this.selection.visible = true;
        this.onPick(hit.point.clone().add(this.center).toArray() as Vec3, hit.faceIndex ?? -1, record, this.document!.meshes[record.mesh].source);
      }
    });
    new ResizeObserver(() => this.resize()).observe(element);
    this.renderer.setAnimationLoop(time => {this.advancePreview(time); this.controls.update(); this.renderer.render(this.scene, this.camera);});
  }
  private resize() {
    const width = this.element.clientWidth, height = this.element.clientHeight;
    if (!width || !height) return;
    this.camera.aspect = width/height; this.camera.updateProjectionMatrix(); this.renderer.setSize(width, height);
    for (const child of this.route.children) if (child instanceof Line2) child.material.resolution.set(width,height);
  }
  clear() {
    ++this.generation;
    this.abort?.abort(); this.abort = null;
    this.clearRoute(); this.drawTrajectory([]);
    this.model.clear();
    for (const group of [this.navigation, this.endpoints]) this.disposeGroup(group);
    for (const child of this.unknowns.children) {const point = child as THREE.Points; point.geometry.dispose(); (point.material as THREE.Material).dispose();}
    this.unknowns.clear();
    for (const geometry of this.geometries.values()) geometry.dispose();
    for (const material of this.materials) material.dispose();
    for (const texture of this.textures.values()) texture.dispose();
    this.textures.clear(); this.displayStatus = null;
    this.geometries.clear(); this.materials = [];
    this.document = null; this.selection.visible = false;
    this.holdingStatus = null;
    this.disposeGroup(this.coverage);
    for(const child of this.portals.children)(child as THREE.Sprite).material.dispose();
    this.portals.clear();
  }
  private async request(path: string, signal: AbortSignal) {
    const response = await fetch(path, {signal});
    if (!response.ok) throw new Error(`场景加载失败 (${response.status})`);
    return response;
  }
  async load(ref: SceneRef, base = `/api/scenes/${encodeURIComponent(ref.id)}`): Promise<number | null> {
    this.clear();
    const generation = this.generation;
    const controller = new AbortController(); this.abort = controller; const signal = controller.signal;
    const workers = async (count:number, work:() => Promise<void>) => {
      const results = await Promise.allSettled(Array.from({length:count}, async () => {
        try {await work();} catch (error) {controller.abort(); throw error;}
      }));
      const rejected = results.filter((result):result is PromiseRejectedResult => result.status === 'rejected');
      if (rejected.length) throw (rejected.find(result => result.reason?.name !== 'AbortError') ?? rejected[0]).reason;
    };
    const pendingGeometries = new Map<string, THREE.BufferGeometry>();
    const pendingTextures = new Map<string, THREE.Texture>();
    try {
      const doc: SceneDocument = await (await this.request(`${base}/document`, signal)).json();
      if (doc.schema !== 1 || doc.id !== ref.id) throw new Error('场景包身份不匹配');
      const objects = new Map<string, SceneObject>();
      const chunks = Object.keys(doc.chunks);
      // The package is a finite sample window; load its 64m manifests, not a world mesh.
      let nextChunk = 0;
      await workers(Math.min(4, chunks.length), async () => {
        while (nextChunk < chunks.length) {
          const key = chunks[nextChunk++];
          const chunk: {objects:SceneObject[]} = await (await this.request(`${base}/chunks/${key}`, signal)).json();
          for (const object of chunk.objects) {
            if(object.layer==='collision' && (object.physical===false || object.collider?.enabled===false || object.collider?.is_trigger))continue;
            objects.set(object.id, object);
          }
        }
      });
      const keys = [...new Set([...objects.values()].map(object => object.mesh))];
      const display: SceneDisplay | null = ref.kind==='prepared_world_window'
        ? await (await this.request(`${base}/display`,signal)).json() : null;
      let nextMesh = 0;
      await workers(Math.min(6, keys.length), async () => {
        while (nextMesh < keys.length) {
          const key = keys[nextMesh++];
          const buffer = await (await this.request(`${base}/meshes/${key}`, signal)).arrayBuffer();
          const header = new DataView(buffer), nv = header.getInt32(4,true), nf = header.getInt32(8,true);
          if (header.getInt32(0,true) !== 0x314e4947 || nv <= 0 || nf <= 0 || buffer.byteLength !== 12+12*(nv+nf)) throw new Error('网格格式错误');
          const geometry = new THREE.BufferGeometry();
          geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer,12,nv*3),3));
          geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer,12+nv*12,nf*3),1));
          const uv=display?.meshes[key]?.uv;
          if(uv){
            if(uv.length!==nv*2 || !uv.every(Number.isFinite))throw new Error('源 UV 与网格顶点不匹配');
            geometry.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));
          }
          geometry.computeVertexNormals(); geometry.computeBoundingSphere();
          pendingGeometries.set(key, geometry);
        }
      });
      // Fetch and decode textures under the same load owner as source geometry.
      const textureKeys=[...new Set(Object.values(display?.objects??{}).flatMap(o=>o.preview?[o.preview.texture]:[]))];
      let nextTexture=0;
      await workers(Math.min(4,textureKeys.length),async()=>{
        while(nextTexture<textureKeys.length){
          const key=textureKeys[nextTexture++];
          const blob=await (await this.request(`${base}/display-textures/${key}`,signal)).blob();
          const bitmap=await createImageBitmap(blob,{imageOrientation:'flipY'});
          const texture=new THREE.CanvasTexture(bitmap);texture.colorSpace=THREE.SRGBColorSpace;
          texture.wrapS=texture.wrapT=THREE.RepeatWrapping;
          texture.addEventListener('dispose',()=>bitmap.close());
          pendingTextures.set(key,texture);
        }
      });
      const regional=ref.kind==='prepared_world_window';
      const holding: {surfaces:Record<'stand'|'climb'|'float'|'shallow',Vec3[][]>;missing:string[];counts:Record<string,number>} | null = regional
        ? await (await this.request(`${base}/holding-surfaces`,signal)).json() : null;
      const polygons: Vec3[][] = !regional && ref.navigation_ready ? await (await this.request(`${base}/navigation-surface`, signal)).json() : [];
      if (generation !== this.generation) {for (const g of pendingGeometries.values()) g.dispose(); for(const t of pendingTextures.values())t.dispose(); return null;}
      this.document = doc; this.geometries = pendingGeometries;
      this.textures=pendingTextures;this.displayStatus=display?.coverage??null;
      this.center.fromArray(doc.focus);
      if(ref.kind==='prepared_world_window'){
        for(const bounds of doc.coverage??[ref.bounds])this.coverage.add(new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3().fromArray(bounds[0]).sub(this.center),new THREE.Vector3().fromArray(bounds[1]).sub(this.center)),0x62bce0));
      }
      this.extent = Math.max(ref.bounds[1][0]-ref.bounds[0][0], ref.bounds[1][2]-ref.bounds[0][2], 10);
      const groups = new Map<string, SceneObject[]>();
      for (const object of objects.values()) {
        const appearance=display?.objects[object.id];
        const mirrored = new THREE.Matrix4().fromArray(object.matrix.flat()).transpose().determinant() < 0;
        const key = `${object.layer}:${object.mesh}:${this.renderRole(object)}:${appearance?.preview?.material??''}:${appearance?.visibility.serialized_visible??true}:${object.placement_uncertainty.length > 0}:${mirrored ? object.id : ''}`;
        const group = groups.get(key) ?? []; group.push(object); groups.set(key,group);
      }
      for (const records of groups.values()) {
        const first = records[0], geometry = this.geometries.get(first.mesh)!;
        const appearance=display?.objects[first.id],preview=appearance?.preview;
        // Source terrain/collision may share faces with render meshes. Keep the
        // white model in front at equal depth, without moving world geometry.
        const leaf=first.layer==='render' && /leaf/i.test(first.name),collision=first.layer==='collision';
        const material = new THREE.MeshStandardMaterial({color:collision?'#49c8e5':first.layer==='terrain'?'#8b9b92':'#e4e9e8', roughness:.9, side:THREE.DoubleSide, transparent:leaf||collision, opacity:collision ? .35 : leaf ? .3 : 1, depthWrite:!leaf&&!collision, polygonOffset:first.layer !== 'render', polygonOffsetFactor:collision ? -1 : 2, polygonOffsetUnits:collision ? -1 : 2});
        if(preview && geometry.hasAttribute('uv')){
          const texture=this.textures.get(preview.texture)!.clone();
          texture.repeat.set(preview.scale.X,preview.scale.Y);texture.offset.set(preview.offset.X,preview.offset.Y);
          texture.needsUpdate=true;
          // Clones share the source bitmap; it is closed by the owning source texture.
          this.textures.set(`${first.id}:material`,texture);
          material.map=texture;material.alphaTest=preview.alpha_test;
          material.transparent=false;material.opacity=1;material.depthWrite=true;
        }
        if(this.renderRole(first)==='water'){
          material.color.set('#267caa');material.transparent=true;material.opacity=.25;material.depthWrite=false;
        }
        this.materials.push(material);
        const matrices = records.map(record => new THREE.Matrix4().fromArray(record.matrix.flat()).transpose());
        for (const matrix of matrices) {matrix.elements[12] -= this.center.x; matrix.elements[13] -= this.center.y; matrix.elements[14] -= this.center.z;}
        let mesh: THREE.Mesh;
        if (matrices[0].determinant() < 0) {
          mesh = new THREE.Mesh(geometry, material); mesh.matrixAutoUpdate = false; mesh.matrix.copy(matrices[0]);
        } else {
          const instanced = new THREE.InstancedMesh(geometry, material, records.length);
          matrices.forEach((matrix,index) => instanced.setMatrixAt(index,matrix));
          instanced.computeBoundingSphere(); mesh = instanced;
        }
        mesh.userData = {records, layer:first.layer, role:this.renderRole(first), sourceVisible:appearance?.visibility.serialized_visible??true, uncertain:first.placement_uncertainty.length > 0, leaf:!regional && /leaf/i.test(first.name), baseColor:material.color.clone()};
        this.model.add(mesh);
      }
      const issuePositions = doc.issues.filter(issue => issue.in_window && issue.position && (!issue.extent_known || issue.reasons.some(reason => !reason.startsWith('omitted_')))).map(issue => new THREE.Vector3().fromArray(issue.position!).sub(this.center));
      if (issuePositions.length) this.unknowns.add(new THREE.Points(new THREE.BufferGeometry().setFromPoints(issuePositions), new THREE.PointsMaterial({color:'#ff785a',size:7,sizeAttenuation:false,depthTest:false})));
      this.drawNavigation(polygons);
      if(holding){
        this.holdingStatus={missing:holding.missing,counts:holding.counts};
        for(const mode of ['stand','climb','float','shallow'] as const){
          const vertices=holding.surfaces[mode].flat(2).map((v,i)=>v-this.center.getComponent(i%3));
          if(!vertices.length)continue;
          const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));geometry.computeVertexNormals();
          const material=new THREE.MeshStandardMaterial({color:{stand:'#83aa71',climb:'#a39786',float:'#6b9fb7',shallow:'#ad92ba'}[mode],roughness:1,side:THREE.DoubleSide,transparent:true,opacity:.65,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-2});
          const mesh=new THREE.Mesh(geometry,material);mesh.renderOrder=3;
          mesh.userData={navigation:true,mode,surfaceOffset:0};mesh.visible=this.holdingVisible[mode];this.navigation.add(mesh);
        }
      }
      this.applyLayers(); this.oblique();
      return [...objects.values()].reduce((sum,object) => sum+doc.meshes[object.mesh].triangles,0);
    } catch (error) {
      for (const g of pendingGeometries.values()) g.dispose();
      for (const t of pendingTextures.values()) t.dispose();
      if (generation !== this.generation) return null;
      this.abort?.abort(); this.clear(); throw error;
    }
  }
  private disposeGroup(group: THREE.Group) {
    for (const child of [...group.children]) {
      group.remove(child);
      if (child instanceof THREE.Mesh || child instanceof THREE.Line) {child.geometry.dispose(); (child.material as THREE.Material).dispose();}
    }
  }
  private drawNavigation(polygons: Vec3[][]) {
    this.disposeGroup(this.navigation);
    const vertices: number[] = [];
    for (const polygon of polygons) for (let i=1; i+1<polygon.length; i++) for (const p of [polygon[0],polygon[i],polygon[i+1]]) vertices.push(p[0]-this.center.x,p[1]-this.center.y+.08,p[2]-this.center.z);
    if (vertices.length) {
      const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
      const mesh = new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({color:'#41bbed',transparent:true,opacity:.4,side:THREE.DoubleSide,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-2}));
      mesh.userData.navigation = true; this.navigation.add(mesh);
    }
    this.navigation.visible = this.navigationVisible;
  }
  navigationLayer(value: boolean) {this.navigationVisible = value; this.navigation.visible = value;}
  holdingLayer(mode:keyof typeof this.holdingVisible,value:boolean){
    this.holdingVisible[mode]=value;
    for(const mesh of this.navigation.children)if(mesh.userData.mode===mode)mesh.visible=value;
  }
  setPortals(portals:{id:number;xyz:Vec3}[],selected?:number){
    for(const child of this.portals.children)(child as THREE.Sprite).material.dispose();
    this.portals.clear();
    for(const p of portals){
      const marker=new THREE.Sprite(new THREE.SpriteMaterial({color:p.id===selected?0xffb347:0xf17edd,depthTest:false,sizeAttenuation:false,toneMapped:false}));
      marker.scale.set(.016,.016,1);marker.position.fromArray(p.xyz).sub(this.center);marker.position.y+=1;
      marker.userData.portal=p.id;marker.renderOrder=6;this.portals.add(marker);
    }
  }
  setEndpoints(start?: Vec3, goal?: Vec3) {
    this.disposeGroup(this.endpoints);
    for (const [point,color] of [[start,0xffbd69],[goal,0xff6f78]] as const) {
      if (!point) continue;
      const dot = new THREE.Mesh(new THREE.SphereGeometry(1,16,10),new THREE.MeshBasicMaterial({color,transparent:true,opacity:1,depthTest:false,depthWrite:false,toneMapped:false}));
      dot.position.fromArray(point).sub(this.center); dot.position.y += .5; dot.renderOrder=12;
      // Keep solid endpoints legible at overview and route zoom levels (14 CSS px).
      dot.frustumCulled=false;
      dot.onBeforeRender=()=>{
        const depth=-dot.position.clone().applyMatrix4(this.camera.matrixWorldInverse).z;
        dot.scale.setScalar(Math.max(depth,0)*Math.tan(THREE.MathUtils.degToRad(this.camera.fov/2))*14/Math.max(this.element.clientHeight,1));
      };
      this.endpoints.add(dot);
    }
  }
  wireframe(value: boolean) {for (const material of this.materials) material.wireframe = value;}
  layer(name: keyof typeof this.layerState, value: boolean) {this.layerState[name] = value; this.applyLayers();}
  private renderRole(object:SceneObject){
    // Preserve source assets. Renderer-only roles do not assert physical support.
    if(/WaterFall|(?:^|_)WaterPlane(?:_|$)/i.test(object.name))return 'water';
    if(object.layer!=='render')return 'solid';
    if(/(?:^|_)ShadowMesh(?:_|$)/i.test(object.name))return 'shadow';
    return 'solid';
  }
  private applyLayers() {
    this.unknowns.visible = this.layerState.unknown;
    for (const child of this.model.children) {
      const data = child.userData;
      child.visible = data.sourceVisible && this.layerState[data.layer as 'render'|'terrain'|'collision'] && (!data.leaf || this.layerState.leaves) && (data.role!=='water'||this.layerState.water) && (data.role!=='shadow'||this.layerState.shadow);
      const material = (child as THREE.Mesh).material as THREE.MeshStandardMaterial;
      material.color.copy(data.baseColor);
      if (this.layerState.unknown && data.uncertain) material.color.set('#e9ad62');
    }
  }
  focusWorld(point:Vec3) {const target = new THREE.Vector3().fromArray(point).sub(this.center); this.camera.up.set(0,1,0); this.camera.position.copy(target).add(new THREE.Vector3(12,10,14)); this.controls.target.copy(target); this.controls.update();}
  focusLandmark() {this.camera.up.set(0,1,0); this.camera.position.set(-18,14,-22); this.controls.target.set(0,5,0); this.controls.update();}
  top() {this.camera.up.set(0, 0, -1); this.camera.position.set(0, this.extent*1.5, .001); this.controls.target.set(0, 0, 0); this.controls.update();}
  oblique() {this.camera.up.set(0, 1, 0); this.camera.position.set(this.extent*.7, this.extent*.65, this.extent*.8); this.controls.target.set(0, 0, 0); this.controls.update();}
  focusRoute() {
    const objects = this.route.children.length ? this.route : this.endpoints;
    if (!objects.children.length) return;
    const bounds = new THREE.Box3().setFromObject(objects);
    const target = bounds.getCenter(new THREE.Vector3());
    const size = Math.max(...bounds.getSize(new THREE.Vector3()).toArray(), 10)*1.4;
    this.camera.up.set(0, 1, 0);
    this.camera.position.copy(target).add(new THREE.Vector3(size*.7, size*.65, size*.8));
    this.controls.target.copy(target); this.controls.update();
  }
  clearRoute() {
    this.stopPreview();
    for (const child of [...this.route.children]) {this.route.remove(child); if (child instanceof THREE.Mesh || child instanceof THREE.Line) {child.geometry.dispose(); (child.material as THREE.Material).dispose();}}
  }
  drawRoute(points: Vec3[], corners: Vec3[] = points) {
    this.clearRoute(); this.addRoute(points, corners, actionColors.walk);
  }
  drawItinerary(segments:RenderSegment[]) {
    this.clearRoute();
    for (const segment of segments) this.addRoute(segment.points, segment.corners, actionColors[segment.mode]);
  }
  private addRoute(points:Vec3[], corners:Vec3[], color:string) {
    if (!points.length) return;
    const linePoints = points.map(p => new THREE.Vector3().fromArray(p).sub(this.center));
    const geometry = new LineGeometry(); geometry.setPositions(linePoints.flatMap(p=>p.toArray()));
    // Fully opaque annotations join the transparent pass after the holding overlays.
    const material = new LineMaterial({color, linewidth:4, transparent:true, opacity:1, depthTest:false, depthWrite:false, toneMapped:false});
    material.resolution.copy(this.renderer.getSize(new THREE.Vector2()));
    const line = new Line2(geometry, material); line.computeLineDistances(); line.renderOrder = 10; this.route.add(line);
    for (const [index, value] of corners.entries()) {
      const point = new THREE.Vector3().fromArray(value).sub(this.center);
      const dot = new THREE.Mesh(new THREE.SphereGeometry(index === 0 || index === corners.length-1 ? .35 : .15, 12, 8), new THREE.MeshBasicMaterial({color, transparent:true, opacity:1, depthTest:false, depthWrite:false, toneMapped:false}));
      dot.position.copy(point); dot.renderOrder = 11; this.route.add(dot);
    }
  }
  playPreview(segments:RenderSegment[]) {
    this.stopPreview();
    if (!segments.length) return;
    this.preview = {segments,segment:0,edge:0,fraction:0,last:performance.now()};
    this.previewMarker.visible = true;
    this.previewMarker.position.fromArray(segments[0].points[0]).sub(this.center);
    this.onPreview(0);
  }
  stopPreview() {this.preview = null; this.previewMarker.visible = false; this.onPreview(null);}
  private advancePreview(time:number) {
    const state = this.preview;
    if (!state) return;
    // Display-only speed, not an estimate of the Traveler's motion physics.
    let remaining = Math.min(.1,Math.max(0,(time-state.last)/1000))*4;
    state.last = time;
    while (state.segment < state.segments.length) {
      const points = state.segments[state.segment].points;
      if (state.edge >= points.length-1) {
        state.segment++; state.edge = 0; state.fraction = 0;
        if (state.segment === state.segments.length) {this.stopPreview(); return;}
        this.onPreview(state.segment); continue;
      }
      const a = new THREE.Vector3().fromArray(points[state.edge]), b = new THREE.Vector3().fromArray(points[state.edge+1]);
      const length = a.distanceTo(b), available = length*(1-state.fraction);
      if (length < .0001 || remaining >= available) {remaining -= available; state.edge++; state.fraction = 0; continue;}
      state.fraction += remaining/length;
      this.previewMarker.position.copy(a.lerp(b,state.fraction)).sub(this.center).add(new THREE.Vector3(0,.5,0));
      return;
    }
  }
  drawTrajectory(points: Vec3[]) {
    for (const child of [...this.trajectory.children]) {
      this.trajectory.remove(child);
      if (child instanceof THREE.Line) {child.geometry.dispose(); (child.material as THREE.Material).dispose();}
    }
    if (!points.length) return;
    const geometry = new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3().fromArray(p).sub(this.center)));
    const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({color:'#ffbd69', depthTest:false}));
    line.renderOrder = 4; this.trajectory.add(line);
  }
}
