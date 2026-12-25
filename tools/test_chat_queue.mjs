// Offline real Preact vnodes and browser transport; no engine or external network.
import assert from 'node:assert/strict';
import {pathToFileURL, fileURLToPath} from 'node:url';
const root = process.argv[2] || fileURLToPath(new URL('..', import.meta.url));
globalThis.navigator ??= {platform: 'Linux', userAgent: 'test'};
globalThis.document = {addEventListener() {}, removeEventListener() {}, getElementById() { return null; }, hidden: false};
globalThis.matchMedia = () => ({matches: false, addEventListener() {}});
const saved = new Map();
globalThis.localStorage = {getItem: k => saved.get(k) ?? null, setItem: (k,v) => saved.set(k,v)};
globalThis.requestAnimationFrame = f => f();
const {S, loadPrefs} = await import(pathToFileURL(root + '/serve/web/state.js'));
loadPrefs();
const chats = await import(pathToFileURL(root + '/serve/web/chats.js'));
const view = await import(pathToFileURL(root + '/serve/web/chat-view.js'));
assert.equal(typeof view.ChatModelSelect, 'function', 'chat offers a real selector');
const targets = await import(pathToFileURL(root + '/serve/web/chat-target.js'));
const catalog = {can_switch_in_place: true, running: 'maya-alpha.json', models: [
  {file:'maya-alpha.json', model:'alpha-alias', ok:true, running:true, settings:{context:8192, images:true}},
  {file:'maya-beta.json', model:'beta-alias', ok:true, running:false, settings:{context:4096, images:false}},
  {file:'maya-missing.json', model:'missing', ok:false, missing:'weights missing', settings:{}}
]};
const calls = [];
globalThis.fetch = async (url, opts = {}) => {
  calls.push({url, opts});
  if (url === 'api/models') return {ok:true, json:async () => catalog};
  return {ok:true, body:new ReadableStream({start(c) {c.enqueue(new TextEncoder().encode('data: {"id":"job-beta","choices":[{"delta":{"content":"beta answer"}}]}\n\ndata: [DONE]\n\n')); c.close();}})};
};
await targets.loadChatModels();
S.health = {model:'alpha-alias', images:true, max_context:8192};
S.metrics = {engine:{config:'maya-alpha.json',model:'alpha-alias'}};
S.healthConfig = 'maya-alpha.json';
S.current = chats.newChatObj();
const c = S.current;
let select = view.ChatModelSelect();
assert.equal(select.type, 'select');
select.props.onChange({target:{value:'maya-beta'}});
assert.equal(c.targetModel, 'maya-beta', 'canonical stem, never display alias');
assert.equal(calls.filter(x => x.opts.method === 'POST').length, 0, 'selection never loads a model');
S.draft = 'Original beta question';
await chats.send();
const post = calls.find(x => x.url === 'v1/chat/completions');
assert(post);
const body = JSON.parse(post.opts.body);
assert.equal(body.model, 'maya-beta');
assert.equal(body.messages.at(-1).content, 'Original beta question');
const {model: submittedModel, messages: submittedMessages, stream: submittedStream, ...targetOverrides} = body;
assert.deepEqual(Object.values(targetOverrides), [true], 'only the transport resume marker is sent; no resident settings');
assert.equal(c.messages.at(-1).text, 'beta answer');
console.log('PASS: selector uses canonical target without load; send uses target defaults.');

const flush = () => new Promise(r => setImmediate(r));
const streams = [];
globalThis.fetch = async (url, opts = {}) => {
  calls.push({url, opts});
  if (url !== 'v1/chat/completions') return {ok:true, json:async () => ({cancelled:true})};
  const i = streams.length;
  return {ok:true, body:new ReadableStream({start(controller) {
    streams.push(controller);
    controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify({id:`concurrent-${i}`, choices:[]})}\n\n`));
    opts.signal.addEventListener('abort', () => controller.error(new DOMException('Stopped', 'AbortError')));
  }})};
};
S.current = chats.newChatObj();
const a = S.current;
chats.chooseChatModel('maya-alpha'); S.draft='alpha original';
const first = chats.send(); await flush();
const b = chats.newChatObj(); chats.openChat(b);
chats.chooseChatModel('maya-beta'); S.draft='beta original';
S.reload = {to:4096};
const second = chats.send(); await flush();
assert.equal(streams.length, 2, 'another chat submits during active work and drain/load');
assert.equal(a.messages.at(-1).job, 'concurrent-0');
assert.equal(b.messages.at(-1).job, 'concurrent-1');
S.health.model='other-resident';
chats.chooseChatModel('maya-alpha');
assert.equal(b.messages.at(-1).model, 'maya-beta', 'selection/health changes never retarget submitted work');
chats.stopAnswer(); await second;
const cancelled = calls.filter(x => x.url.endsWith('/cancel')).map(x => JSON.parse(x.opts.body).id);
assert.deepEqual(cancelled, ['concurrent-1'], 'stop only cancels current chat');
assert(!a.messages.at(-1).stopped);
streams[0].enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"alpha finished"}}]}\n\ndata: [DONE]\n\n'));
streams[0].close(); await first;
assert.equal(a.messages.at(-1).text, 'alpha finished');
assert(b.messages.at(-1).stopped);
S.reload = null;
console.log('PASS: concurrent chat ownership, drain submission, immutable targets, scoped cancel.');

S.health = {model:'alpha-alias', images:true, max_context:8192};
globalThis.fetch = async (url, opts = {}) => {
  calls.push({url, opts});
  if (url === 'api/models') return {ok:true, json:async () => catalog};
  return new Promise((resolve, reject) => opts.signal.addEventListener('abort', () => reject(new DOMException('Stopped','AbortError'))));
};
S.current = chats.newChatObj();
const waitingChat = S.current;
chats.chooseChatModel('maya-beta'); S.draft='queued before headers';
const waiting = chats.send(); await flush();
const stored = saved.get('maya.chats-fallback');
const persistedWait = JSON.parse(stored).find(x => x.id === waitingChat.id);
assert.equal(persistedWait.messages.at(-1).pending, true, 'pre-id request is persisted before network');
assert.equal(persistedWait.messages.at(-1).model, 'maya-beta');
assert.equal(chats.chatRequestStatus(), 'Queued for maya-beta', 'queued status belongs to submitted request');
chats.chooseChatModel('maya-alpha');
assert.equal(chats.chatRequestStatus(), 'Queued for maya-beta', 'status does not follow next-turn selection');
chats.stopAnswer(); await waiting;
assert.equal(calls.filter(x => x.url.endsWith('/cancel')).length, 1, 'pre-id abort never cancels another job');
saved.set('maya.chats-fallback', stored);
saved.set('maya.current-chat', JSON.stringify(waitingChat.id));
await chats.loadChats();
assert(S.current.messages.at(-1).error.includes('interrupted'), 'reload without server identity visibly requires explicit retry');
assert(!S.current.messages.at(-1).pending);
assert.equal(S.current.targetModel, 'maya-beta', 'persisted chat target survives reload');
await targets.loadChatModels();
S.health.model='beta-alias';
S.metrics = {engine:{config:'maya-beta.json',model:'beta-alias'}};
S.healthConfig = 'maya-beta.json';
assert.equal(S.current.targetModel, 'maya-beta');
S.current = chats.newChatObj();
assert.equal(S.current.targetModel, 'maya-beta', 'new chat defaults to current resident, independently of prior chat');
console.log('PASS: pre-header persistence, scoped abort, interrupted reload and per-chat model defaults.');

const textOf = v => v == null || typeof v === 'boolean' ? '' : Array.isArray(v) ? v.map(textOf).join(' ')
  : typeof v === 'object' ? textOf(v.props?.children) : String(v);
S.health = {model:'alpha-alias', images:true, max_context:8192};
chats.chooseChatModel('maya-beta');
assert.equal(typeof view.ModelCard, 'function');
const card = textOf(view.ModelCard({phone:false}));
assert(card.toLowerCase().includes('beta') && !card.toLowerCase().includes('alpha'), `greeting names chat target: ${card}`);
assert(card.includes('4K'), 'greeting context belongs to target');
S.attachments = [{kind:'image', url:'data:image/png;base64,abc', name:'old-image'}]; S.draft='Keep this draft';
const beforePosts = calls.filter(x => x.url === 'v1/chat/completions').length;
await chats.send();
assert.equal(calls.filter(x => x.url === 'v1/chat/completions').length, beforePosts, 'incompatible image rejected before submission');
assert.equal(S.draft, 'Keep this draft');
assert(S.toasts.at(-1).text.includes('image'));
S.attachments=[];
S.current.targetModel='uninstalled-model';
S.current.messages=[{id:'u',role:'user',text:'keep'},{id:'a',role:'assistant',text:'keep answer'}];
chats.regenerate();
assert.equal(S.current.messages.length, 2, 'invalid target rejected before destructive regenerate');
catalog.can_switch_in_place = false;
assert.equal(view.ChatModelSelect(), null, 'legacy server has no request selector');
assert.equal(targets.targetModel(), 'alpha-alias');
S.answers.set('other', {chat:{id:'other'}});
assert(chats.chatBlocked(), 'disabled mode retains singleton/global submission gate');
S.answers.clear();
S.reload={}; assert(chats.reloadBlocks()); S.reload=null;
console.log('PASS: target attribution/context, incompatible attachments, invalid regenerate and legacy gates.');

const models = await import(pathToFileURL(root + '/serve/web/models.js'));
assert.equal(typeof models.Card, 'function', 'real model overview card is testable');
const row = {file:'maya-beta.json',model:'beta-alias',quant:'Test',ok:true,running:false,family:'glm',
  settings:{context:4096,gpus:[],images:false},choices:{}};
models.MS.data={models:[row],can_switch_in_place:true,loaded:true};
const find = (v, p) => Array.isArray(v) ? v.flatMap(x => find(x,p)) : !v || typeof v !== 'object' ? []
  : [...(p(v) ? [v] : []), ...find(v.props?.children,p)];
const modelCard=models.Card({m:row});
const loadButton=find(modelCard,v => v.type === 'button' && textOf(v).includes('Load model'))[0];
assert(loadButton, 'Models overview explicitly says Load model');
loadButton.props.onClick();
assert(S.dialog.title.startsWith('Load '));
assert.equal(S.dialog.actions.at(-1).label, 'Load model');
S.dialog.actions[0].run();
console.log('PASS: rendered Models overview Load model action and coherent confirmation.');

catalog.can_switch_in_place = true; S.health={model:'alpha-alias'};
S.current=chats.newChatObj(); chats.chooseChatModel('maya-beta'); S.draft='original immutable prompt';
const reconnectChat=S.current, network=[];
globalThis.fetch=async (url, opts={}) => {
  network.push({url,opts});
  if (url === 'api/tokens') return {ok:true,json:async()=>({tokens:10})};
  const items = url === 'v1/chat/completions' ? [{id:'resume-fixed',choices:[]}]
    : [{id:'resume-fixed',choices:[{delta:{content:'recovered'},finish_reason:'stop'}]}, '[DONE]'];
  if(url === 'v1/chat/completions') {S.health.model='beta-alias'; S.current=chats.newChatObj();}
  return {ok:true,body:new ReadableStream({start(c){for(const x of items)c.enqueue(new TextEncoder().encode(`data: ${typeof x === 'string'?x:JSON.stringify(x)}\n\n`));c.close();}})};
};
await chats.send();
assert.equal(network.filter(x=>x.url==='v1/chat/completions').length,1,'disconnect never repeats admission');
assert(network.some(x => {
  const u = new URL(x.url, 'http://test.invalid');
  return u.pathname.endsWith('/stream') && u.searchParams.get('id') === 'resume-fixed' && u.searchParams.get('from') === '1';
}));
assert.equal(reconnectChat.messages.at(-1).model,'maya-beta');
assert.equal(reconnectChat.messages.at(-1).text,'recovered');
assert(JSON.parse(network[0].opts.body).messages.some(x=>x.content==='original immutable prompt'));

S.current=reconnectChat; chats.chooseChatModel('maya-alpha'); S.draft='load will fail';
globalThis.fetch=async()=>({ok:false,status:503,json:async()=>({error:{message:'mock load failure'}})});
await chats.send();
assert.equal(S.current.targetModel,'maya-alpha');
assert.equal(S.current.messages.at(-1).model,'maya-alpha');
assert.equal(S.current.messages.at(-1).error,'mock load failure');
assert.equal(S.answers.size,0);
console.log('PASS: immutable reconnect identity/prompt and visible model-load failure.');

catalog.models.push({file:'maya-alpha-other.json', model:'alpha-alias', ok:true, settings:{context:2048, images:false}});
S.health={model:'alpha-alias',images:true,max_context:8192};
S.metrics={engine:{config:'maya-alpha.json',model:'alpha-alias'}}; S.healthConfig='maya-alpha.json';
chats.chooseChatModel('maya-alpha-other');
assert.equal(targets.residentTarget(), false, 'same API label does not make a different canonical config resident');
assert.equal(targets.targetHealth().max_context, 2048);
assert.equal(targets.targetHealth().images, false);
chats.chooseChatModel('maya-alpha'); assert(targets.residentTarget(), 'bound canonical config can use its own controls');
S.metrics.engine.config='maya-alpha-other.json';
assert.equal(targets.residentTarget(), false, 'old catalog cannot override live canonical config');
chats.chooseChatModel('maya-alpha-other');
assert.equal(targets.residentTarget(), false, 'health from previous config is not valid through duplicate labels');
S.healthConfig='maya-alpha-other.json';
assert(targets.residentTarget());
S.healthConfig=null;
assert.equal(targets.residentTarget(), false, 'unknown health binding conservatively omits resident overrides');
console.log('PASS: distinct canonical configs never borrow controls/capabilities through a shared API label.');

const refreshed=structuredClone(catalog);
refreshed.models.find(x=>x.file==='maya-alpha-other.json').settings.context=16384;
globalThis.fetch=async()=>({ok:true,json:async()=>refreshed});
await models.loadModels();
assert.equal(targets.CM.data, refreshed, 'Models settings/save refresh updates chat catalog too');
assert.equal(targets.targetHealth().max_context, 16384);
const focused=view.ChatModelSelect();
assert(focused.props.class.includes('chat-model-select'), 'selector has bounded mobile sizing');
assert.equal(focused.props['aria-label'], 'Model for this chat');
let reads=0;
globalThis.fetch=async(url)=>{assert.equal(url,'api/models'); ++reads; return {ok:true,json:async()=>refreshed};};
await focused.props.onFocus();
assert.equal(reads,1,'focusing selector refreshes stale installation/settings metadata, with GET only');
const deferred=()=>{let resolve;const promise=new Promise(r=>resolve=r);return {promise,resolve};};
const oldCatalog=deferred();
globalThis.fetch=()=>oldCatalog.promise;
const staleCatalog=targets.loadChatModels();
globalThis.fetch=async()=>({ok:true,json:async()=>catalog});
await models.loadModels();
oldCatalog.resolve({ok:true,json:async()=>refreshed}); await staleCatalog;
assert.equal(targets.CM.data,catalog,'late old catalog cannot undo current Models-page metadata');
globalThis.fetch=async()=>{throw new Error('catalog unavailable');};
await targets.loadChatModels();
assert(targets.targetError().includes('catalog unavailable'),'failed metadata refresh visibly blocks stale-target submission');
globalThis.fetch=async()=>({ok:true,json:async()=>catalog}); await targets.loadChatModels();
console.log('PASS: settings/catalog refresh, stale-response rejection, visible refresh failure and accessible selector.');

const server=await import(pathToFileURL(root+'/serve/web/server.js'));
S.metrics={engine:{config:'maya-alpha.json',model:'alpha-alias'}};
const oldHealth=deferred();
globalThis.fetch=()=>oldHealth.promise;
const loadingHealth=server.loadHealth();
S.metrics={engine:{config:'maya-alpha-other.json',model:'alpha-alias'}};
oldHealth.resolve({json:async()=>({model:'alpha-alias'})}); await loadingHealth;
assert.equal(S.healthConfig,null,'a swap across a health fetch invalidates its config binding even through identical labels');
globalThis.fetch=async()=>({json:async()=>({model:'alpha-alias'})});
await server.loadHealth();
assert.equal(S.healthConfig,'maya-alpha-other.json');
console.log('PASS: health defaults bind only to a stable live canonical config.');

const duplicateSelect=view.ChatModelSelect();
const alphaOptions=find(duplicateSelect,v=>v.type==='option' && ['maya-alpha','maya-alpha-other'].includes(v.props.value));
assert(alphaOptions.every(v=>textOf(v).includes(v.props.value)), 'duplicate display aliases are distinguishable by canonical config');

catalog.can_switch_in_place=false;
S.current=chats.newChatObj();
S.current.messages=[{id:'legacy-u',role:'user',text:'old prompt'},
  {id:'legacy-a',role:'assistant',text:'',pending:true,job:'legacy-job'}];
S.answers.set('legacy-background',{chat:{id:'legacy-background'}});
let legacyResumes=0;
globalThis.fetch=async()=>{++legacyResumes;return {ok:true,body:new ReadableStream({start(c){c.close();}})};};
chats.resumePending();
assert.equal(legacyResumes,0,'legacy resume retains global busy gate, not just legacy Send');
S.answers.clear();
console.log('PASS: distinguishable config choices and disabled-mode resume isolation.');
