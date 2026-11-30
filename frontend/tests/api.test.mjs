import {test} from 'node:test';
import assert from 'node:assert/strict';
import {Api} from '../src/api.ts';

const json = (body, status = 200) => new Response(JSON.stringify(body), {status});

test('first POST obtains a session before dispatch', async t => {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push(path);
    if (path === '/api/session') return json({token: 'current'});
    assert.equal(options.headers['X-MyGI-Token'], 'current');
    return json({ok: true});
  });
  assert.deepEqual(await new Api().post('/api/routes', {}), {ok: true});
  assert.deepEqual(calls, ['/api/session', '/api/routes']);
});

test('server restart refreshes session and dispatches rejected request once', async t => {
  let sessions = 0, dispatched = 0;
  const tokens = [];
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    if (path === '/api/session') return json({token: ++sessions === 1 ? 'old' : 'new'});
    const token = options.headers['X-MyGI-Token'];
    tokens.push(token);
    if (token === 'old') return json({detail: 'Missing control session token'}, 403);
    dispatched++;
    assert.equal(options.keepalive, true);
    assert.deepEqual(JSON.parse(options.body), {goal: [1, 2, 3]});
    return json({ok: true});
  });
  const api = new Api();
  await api.initialize();
  await api.post('/api/routes', {goal: [1, 2, 3]}, true);
  assert.deepEqual(tokens, ['old', 'new']);
  assert.equal(dispatched, 1);
});

test('other rejections and handler failures never replay an action', async t => {
  let posts = 0;
  t.mock.method(globalThis, 'fetch', async path => {
    if (path === '/api/session') return json({token: 'current'});
    posts++;
    return json({detail: 'Untrusted request origin'}, 403);
  });
  await assert.rejects(new Api().post('/api/navigate', {}), /Untrusted request origin/);
  assert.equal(posts, 1);
});

test('refresh rejection is bounded to one retry', async t => {
  let posts = 0;
  t.mock.method(globalThis, 'fetch', async path => {
    if (path === '/api/session') return json({token: 'current'});
    posts++;
    return json({detail: 'Missing control session token'}, 403);
  });
  await assert.rejects(new Api().post('/api/routes', {}), /Missing control session token/);
  assert.equal(posts, 2);
});
