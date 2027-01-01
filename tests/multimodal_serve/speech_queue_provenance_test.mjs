// Exercise the real queue capture and tab-local voice identity without a browser or server.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {t} from './english_test.mjs';

const ui = new URL('../../tools/multimodal/ui/', import.meta.url);
const voices = readFileSync(new URL('voices.js', ui), 'utf8');
const app = readFileSync(new URL('app.js', ui), 'utf8');
const provenance = voices.slice(voices.indexOf('const savedVoiceTokens ='), voices.indexOf('function savedReferenceName'))
  .replaceAll('export function ', 'function ');
const helpers = app.slice(app.indexOf('const withoutReference ='), app.indexOf('// The names that a line')) ;
const queue = app.slice(app.indexOf('const speechQueue = []'), app.indexOf('async function checkSavedVoices'));
const context = vm.createContext({
  t,
  S: {speech: {model: 'qwen', job: {}}, manifests: {qwen: {id: 'qwen', params: {voice: {values: []}, ref_text: {server: 'reference_text'}, x_vector_only: {server: 'control.x_vector_only_mode'}, speed: {type: 'float'}}}}, ref: {name: 'Unrelated.wav'}, refText: 'unrelated'},
  box: {value: 'Studio: First\nOther: Second', focus() {}},
  micOpen: () => false, keyOf: x => x, refRole: () => 'ref_audio',
  names: () => [], builtIn: () => false, cast: () => [{voice: 'Studio', text: 'First'}, {voice: 'Other', text: 'Second'}],
  formatOf: () => 'wav', keepText() {}, copyProblem: () => null, tagOf: () => 'f32',
  SOUND_ONLY: 'x_vector_only', isRefText: p => p.server === 'reference_text',
  speechOptions: () => ({response_format: 'wav'}), sentDevice: take => ({...take.threads && {threads: take.threads}}), speechTake: () => ({threads: 4, ref: 'Unrelated.wav', set: {ref_text: 'unrelated', x_vector_only: true, speed: 1.2}, values: {ref_text: 'unrelated', x_vector_only: true, speed: 1.2}}), deviceField: () => ({}),
  params: () => ({ref_text: 'unrelated', x_vector_only: true, speed: 1.2}), watching: () => false, streamOn: () => false, grow() {}, drawSpeechQueue() {}, drawDock() {}, note() {},
});
vm.runInContext(provenance + '\n' + helpers + '\n' + queue + `
  speak();
  globalThis.queued = speechQueue[0];
  globalThis.queuedItems = speechQueue;
  globalThis.validate = () => checkVoiceTokens(queued.voiceTokens);
  globalThis.removeVoice = name => savedVoiceTokens.delete(name);
  globalThis.saveVoice = name => savedVoiceTokens.set(name, Symbol());
`, context);
assert.equal(context.queued.body.threads, 4); // what the take was started with goes with its request
assert.equal(context.queued.reference, null);
assert.equal(context.queued.take.ref, '');
assert.equal('referenceText' in context.queued, false);
for (const params of [context.queued.take.set, context.queued.take.values, context.queued.body.params]) {
  assert.equal('ref_text' in params, false);
  assert.equal('x_vector_only' in params, false);
  assert.equal(params.speed, 1.2);
}
assert.deepEqual([...context.queued.saved], ['Studio', 'Other']);
context.cast = () => [{voice: 'Studio', text: 'First'}, {voice: '', text: 'Second'}];
context.box.value = 'Mixed';
vm.runInContext('speak()', context);
assert.equal(context.queuedItems[1].reference, context.S.ref);
assert.equal(context.queuedItems[1].take.ref, 'Unrelated.wav');
assert.equal(context.queuedItems[1].referenceText, 'unrelated');
for (const params of [context.queuedItems[1].take.set, context.queuedItems[1].take.values, context.queuedItems[1].body.params]) {
  assert.equal(params.ref_text, 'unrelated');
  assert.equal(params.x_vector_only, true);
  assert.equal(params.speed, 1.2);
}
assert.doesNotThrow(() => context.validate());
context.removeVoice('Studio');
context.saveVoice('Studio');
assert.throws(() => context.validate(), /Studio was deleted or replaced/);
console.log('PASS queued all-named cast excludes unused recording and detects same-tab voice replacement');
