import type {Vec3} from './types';

type Input = Pick<HTMLInputElement, 'value' | 'addEventListener'>;

// The field presents two decimals; a picked contact point keeps its exact position.
export class CoordinateInput {
  private precise: Vec3 | undefined;
  private readonly input: Input;

  constructor(input: Input) {
    this.input = input;
    input.addEventListener('input', () => { this.precise = undefined; });
    input.addEventListener('blur', () => {
      try { this.set(this.read()); } catch { /* Keep incomplete input editable. */ }
    });
  }

  read(): Vec3 {
    if (this.precise) return [...this.precise];
    const parts = this.input.value.trim().split(/[,，\s]+/);
    const point = parts.map(Number);
    if (parts.length !== 3 || parts.some(v => !v) || point.some(v => !Number.isFinite(v))) {
      throw Error('需要三个坐标');
    }
    return point as Vec3;
  }

  set(point: Vec3): void {
    this.precise = [...point];
    this.input.value = point.map(v => Number(v.toFixed(2)).toFixed(2)).join(', ');
  }

  clear(): void {
    this.precise = undefined;
    this.input.value = '';
  }

  swap(other: CoordinateInput): void {
    [this.precise, other.precise] = [other.precise, this.precise];
    [this.input.value, other.input.value] = [other.input.value, this.input.value];
  }
}
