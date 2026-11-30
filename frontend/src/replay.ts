import type {Api} from './api';
import type {Run, TimelineEvent} from './types';

export class Replay {
  private frames: TimelineEvent[] = [];
  private events: TimelineEvent[] = [];
  private run: Run | null = null;
  onTimeline: (events: TimelineEvent[], frame: TimelineEvent) => void = () => {};
  onRun: (run: Run | null) => Promise<void> = async () => {};
  private generation = 0;
  constructor(private api: Api, private select: HTMLSelectElement, private slider: HTMLInputElement,
              private image: HTMLImageElement, private description: HTMLElement) {
    select.addEventListener('change', () => void this.load());
    slider.addEventListener('input', () => this.seek());
  }
  async refresh() {
    const current = this.select.value;
    const runs = await this.api.get<Run[]>('/api/runs');
    this.select.replaceChildren(new Option('选择历史运行', ''), ...runs.map(run => new Option(`${run.started_at.slice(0,19)} · ${run.kind} · ${run.status}`, run.id)));
    this.select.value = current;
  }
  async load() {
    const id = this.select.value;
    const generation = ++this.generation;
    this.run = null; this.events = []; this.frames = [];
    this.image.removeAttribute('src');
    this.slider.max = this.slider.value = '0'; this.slider.disabled = true;
    this.description.textContent = id ? '正在加载所选记录…' : '选择一条记录，按捕获时间检查画面与输入。回放不会执行动作。';
    try {
      await this.onRun(null);
      if (!id) return;
      const [timeline, runs] = await Promise.all([this.api.get<{events: TimelineEvent[]}>(`/api/runs/${id}`), this.api.get<Run[]>('/api/runs')]);
      if (generation !== this.generation) return;
      this.run = runs.find(run => run.id === id) ?? null;
      if (this.run) await this.onRun(this.run);
      if (generation !== this.generation) return;
      this.events = timeline.events; this.frames = this.events.filter(event => event.kind === 'frame');
      this.slider.max = String(Math.max(0, this.frames.length-1)); this.slider.disabled = !this.frames.length;
      if (!this.frames.length) {this.description.textContent = `${this.run?.status} · ${this.run?.error ?? '这次运行没有捕获画面'}`; return;}
      this.seek();
    } catch (error) {if (generation === this.generation) this.description.textContent = (error as Error).message;}
  }
  private seek() {
    const frame = this.frames[Number(this.slider.value)];
    if (!frame || !this.run) return;
    this.image.src = `/api/runs/${this.run.id}/frames/${frame.frame}`;
    const segments = this.events.filter(e => e.kind === 'input_segment' && e.start != null && e.end != null);
    const active = segments.filter(e => frame.captured! >= e.start! && frame.captured! <= e.end!);
    this.description.textContent = `${frame.t.toFixed(2)} s · 画面 ${frame.frame} / ${this.frames.length} · 输入 ${active.map(e => e.keys?.join('+')).join(', ') || '无'} · ${this.run.status}`;
    this.onTimeline(this.events.filter(e => e.frame != null ? e.frame <= frame.frame! : e.t <= frame.t), frame);
  }
}
