// Exercise real browser modules with controlled fetch/body completion order.
import assert from 'node:assert/strict';
import {pathToFileURL, fileURLToPath} from 'node:url';
const root = process.argv[2] || fileURLToPath(new URL('..', import.meta.url));
globalThis.document = {addEventListener() {}, hidden: false};
globalThis.matchMedia = () => ({matches: false, addEventListener() {}});
globalThis.localStorage = {getItem: k => k === 'maya.apikey' ? '"test-key"' : null, setItem() {}};
const api = await import(pathToFileURL(root + '/serve/web/server.js'));
assert.equal(typeof api.loadRequestPrompt, 'function', 'on-demand prompt loader is exported');
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return {promise, resolve}; };
const calls = [];
globalThis.fetch = (url, opts) => {
  const fetch = deferred(), body = deferred();
  calls.push({url, opts, fetch, body});
  return fetch.promise;
};
const response = i => calls[i].fetch.resolve({ok: true, json: () => calls[i].body.promise});
const flush = () => new Promise(resolve => setImmediate(resolve));
const first = api.loadRequestPrompt(1);
assert.equal(calls[0].url, 'metrics/requests/1');
assert.equal(calls[0].opts.headers.Authorization, 'Bearer test-key');
assert.equal(calls[0].opts.cache, 'no-store');
response(0); await flush(); // response headers arrive, JSON decoding is still pending
const second = api.loadRequestPrompt(2);
response(1); calls[1].body.resolve({id: 2, prompt: {text: 'second'}}); await second;
calls[0].body.resolve({id: 1, prompt: {text: 'first'}}); await first;
assert.equal(api.reqOpen.id, 2);
assert.equal(api.reqOpen.body.prompt.text, 'second', 'late JSON cannot spill to another request');
const stale = api.loadRequestPrompt(2); response(2); await flush();
api.closeRequestPrompt();
assert.equal(api.reqOpen.body, null, 'closing drops sensitive decoded text');
const fresh = api.loadRequestPrompt(2); response(3);
calls[3].body.resolve({id: 2, prompt: {text: 'fresh'}}); await fresh;
calls[2].body.resolve({id: 2, prompt: {text: 'stale'}}); await stale;
assert.equal(api.reqOpen.body.prompt.text, 'fresh', 'reopening same id rejects stale completions');
const wrong = api.loadRequestPrompt(3); response(4);
calls[4].body.resolve({id: 4, prompt: {text: 'foreign'}}); await wrong;
assert(api.reqOpen.body.error);
assert(!JSON.stringify(api.reqOpen).includes('foreign'));
const {S} = await import(pathToFileURL(root + '/serve/web/state.js'));
const {MonitorPage} = await import(pathToFileURL(root + '/serve/web/monitor.js'));
function find(v, predicate) {
  if (Array.isArray(v)) return v.flatMap(x => find(x, predicate));
  if (!v || typeof v !== 'object') return [];
  return [...(predicate(v) ? [v] : []), ...find(v.props?.children, predicate)];
}
const esc = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;');
function render(v) {
  if (v == null || typeof v === 'boolean') return '';
  if (Array.isArray(v)) return v.map(render).join('');
  if (typeof v !== 'object') return esc(v);
  if (typeof v.type === 'function') return render(v.type(v.props));
  return `<${v.type}>${render(v.props.children)}</${v.type}>`;
}
S.metrics = {engine: {}, live: {state: 'generating'}, requests: [
  {id: 12, time: 1, model: 'finished-model', finish: 'stop', prompt_tokens: 40, output_tokens: 5, duration_s: .2, switch_s: .3, load_s: .4}],
  queued: [{id: 10, state: 'model_queue', model: 'queued-model', waited_s: 9, load_phase: 'cold_load', load_s: 2}],
  inflight: [{id: 11, state: 'generating', phase: 'answering', model: 'running-model', prompt_tokens: 10, output_tokens: 2, elapsed_s: 1, decode_tok_s: 3}],
  swap: {state: 'loading', phase: 'cold_load', target_model: 'queued-model'}};
const requests = () => {
  const [v] = find(MonitorPage(), v => typeof v.type === 'function' && v.type.name === 'Requests');
  assert(v); return v.type(v.props);
};
api.closeRequestPrompt();
let tree = requests(), text = render(tree);
assert(text.includes('Loading model'));
assert(text.indexOf('queued-model') < text.indexOf('running-model'));
assert(text.indexOf('running-model') < text.indexOf('finished-model'));
assert(text.includes('Switch 0.3 s') && text.includes('Load 0.4 s'));
assert(!text.includes('None finished yet'));
const [button] = find(tree, v => v.type === 'button' && v.props['aria-controls'] === 'req-prompt-11');
assert(button, 'keyboard-accessible real prompt toggle');
button.props.onClick({stopPropagation() {}});
assert.equal(api.reqOpen.id, 11);
const i = calls.length - 1; response(i);
calls[i].body.resolve({id: 11, prompt: {text: '<script>private prompt</script>'}}); await flush();
tree = requests(); text = render(tree);
assert(text.includes('&lt;script>private prompt&lt;/script>'), 'prompt is escaped text, never HTML');
const [detail] = find(tree, v => v.type === 'td' && v.props.id === 'req-prompt-11');
assert.equal(detail.props.colspan, '10');
const [close] = find(tree, v => v.type === 'button' && v.props['aria-controls'] === 'req-prompt-11');
assert.equal(close.props['aria-expanded'], 'true');
close.props.onClick({stopPropagation() {}});
assert.equal(api.reqOpen.id, null); assert.equal(api.reqOpen.body, null);
S.metrics.queued[0] = {...S.metrics.queued[0], load_phase: 'draining', load_s: 0};
assert(render(requests()).includes('Admission queue'));
const {status} = await import(pathToFileURL(root + '/serve/web/sidebar.js'));
S.conn = 'ok';
assert.equal(status().text, 'Loading model', 'cold load must not be presented as a model switch');
S.metrics.swap.phase = 'draining';
assert.equal(status().text, 'Switching · finishing requests');
S.metrics.swap.phase = 'loading';
assert.equal(status().text, 'Switching · loading model');
const {modelTransitionTitle} = await import(pathToFileURL(root + '/serve/web/models.js'));
assert.equal(modelTransitionTitle({phase: 'cold_load', name: 'Cold', why: 'switch'}), 'Loading Cold.');
assert.equal(modelTransitionTitle({phase: 'loading', name: 'Next', why: 'switch'}), 'Switching to Next.');
assert.equal(modelTransitionTitle({name: 'Here', why: 'settings'}), 'Restarting Here with the new engine settings.');
console.log('PASS: prompt transport races and real Preact Recent-requests rendering/toggles/escaping/load labels.');
