/** Pan/zoom only changes the overview camera, never the selected world data. */
export class MapViewport {
  private full=[0,0,1,1];
  private box=[0,0,1,1];
  private drag:{x:number;y:number;box:number[]}|null=null;
  private moved=false;
  constructor(private svg:SVGSVGElement){
    svg.style.touchAction='none';
    svg.addEventListener('wheel',e=>{
      e.preventDefault();
      const point=this.point(e.clientX,e.clientY);
      this.zoom(e.deltaY<0?.8:1.25,point);
    },{passive:false});
    svg.addEventListener('pointerdown',e=>{
      if(e.button!==0)return;
      this.drag={x:e.clientX,y:e.clientY,box:[...this.box]};this.moved=false;
    });
    svg.addEventListener('pointermove',e=>{
      if(!this.drag)return;
      if(!this.moved&&Math.hypot(e.clientX-this.drag.x,e.clientY-this.drag.y)<4)return;
      this.moved=true;svg.setPointerCapture(e.pointerId);
      const matrix=svg.getScreenCTM();if(!matrix)return;
      const delta=new DOMPoint(e.clientX-this.drag.x,e.clientY-this.drag.y);
      this.box=[this.drag.box[0]-delta.x/matrix.a,this.drag.box[1]-delta.y/matrix.d,...this.drag.box.slice(2)];
      this.render();
    });
    const end=()=>{this.drag=null;};
    svg.addEventListener('pointerup',end);svg.addEventListener('pointercancel',end);
    svg.addEventListener('click',e=>{if(this.moved){e.stopImmediatePropagation();e.preventDefault();this.moved=false;}},true);
  }
  setBounds(box:number[]){this.full=[...box];this.reset();}
  reset(){this.box=[...this.full];this.render();}
  focus(x:number,y:number){this.box=[x-3,y-3,6,6];this.render();}
  zoom(factor:number,point=[this.box[0]+this.box[2]/2,this.box[1]+this.box[3]/2]){
    const scale=Math.max(2,Math.min(this.full[2]*2,this.box[2]*factor))/this.box[2];
    this.box=[point[0]+(this.box[0]-point[0])*scale,point[1]+(this.box[1]-point[1])*scale,this.box[2]*scale,this.box[3]*scale];
    this.render();
  }
  private point(x:number,y:number){const matrix=this.svg.getScreenCTM();const p=new DOMPoint(x,y).matrixTransform(matrix!.inverse());return [p.x,p.y];}
  private render(){this.svg.setAttribute('viewBox',this.box.join(' '));}
}
