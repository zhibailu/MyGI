import {test} from 'node:test';
import assert from 'node:assert/strict';
import {CoordinateInput} from '../src/coordinate-input.ts';

function field() {
  const input = Object.assign(new EventTarget(), {value: ''});
  return {input, point: new CoordinateInput(input)};
}

test('contact coordinates display two decimals without moving the query point', () => {
  const {input, point} = field();
  const contact = [123.456789123, 256.667312345, -0.00001];
  point.set(contact);
  assert.equal(input.value, '123.46, 256.67, 0.00');
  input.dispatchEvent(new Event('blur'));
  assert.deepEqual(point.read(), contact);
  const read = point.read();
  read[0] = 0;
  assert.deepEqual(point.read(), contact);
});

test('manual edits replace picked precision and normalize only after editing', () => {
  const {input, point} = field();
  point.set([1.234567, 2, 3]);
  input.value = '4.56789， 5.12345, -6.78901';
  input.dispatchEvent(new Event('input'));
  assert.deepEqual(point.read(), [4.56789, 5.12345, -6.78901]);
  input.dispatchEvent(new Event('blur'));
  assert.equal(input.value, '4.57, 5.12, -6.79');
  assert.deepEqual(point.read(), [4.56789, 5.12345, -6.78901]);
  for (const invalid of ['', '1, 2', '1,,3', '1,2,', 'NaN,2,3']) {
    input.value = invalid;
    input.dispatchEvent(new Event('input'));
    input.dispatchEvent(new Event('blur'));
    assert.equal(input.value, invalid);
    assert.throws(() => point.read(), /需要三个坐标/);
  }
});

test('swap and graph reset preserve the relationship between display and coordinates', () => {
  const start = field(), goal = field();
  const contact = [1.23456789, 2.3456789, 3.456789];
  start.point.set(contact);
  goal.input.value = '7, 8, 9';
  goal.input.dispatchEvent(new Event('input'));
  start.point.swap(goal.point);
  assert.deepEqual(start.point.read(), [7, 8, 9]);
  assert.deepEqual(goal.point.read(), contact);
  assert.equal(goal.input.value, '1.23, 2.35, 3.46');
  goal.point.clear();
  assert.equal(goal.input.value, '');
  assert.throws(() => goal.point.read(), /需要三个坐标/);
});
