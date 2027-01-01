import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const source = readFileSync(new URL('../../tools/multimodal/ui/app.js', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const start = source.indexOf('sheet.addEventListener("keydown", event => {');
const end = source.indexOf('addEventListener("hashchange"', start);
assert.ok(start >= 0 && end > start);
let handle, focused = '', clicked = '';
const search = {value:'a', hidden:false, focus(){ focused = 'search'; }};
const cards = [
  {id:'pending', disabled:true, offsetTop:0}, {id:'amy', offsetTop:0}, {id:'disabled2', disabled:true, offsetTop:0},
  {id:'hfc', offsetTop:10}, {id:'pending3', disabled:true, offsetTop:10}, {id:'id', offsetTop:10},
  {id:'vi', offsetTop:20}, {id:'end', offsetTop:20}, {id:'hidden', hidden:true, offsetTop:20},
].map(card => ({...card, click(){clicked=this.id;}, focus(){focused=this.id;}}));
const document = {dir:'ltr'};
new Function('sheet', '$', '$$', 'document', source.slice(start, end))(
  {addEventListener(type, fn){ assert.equal(type, 'keydown'); handle = fn; }}, () => search, () => cards, document);
function press(target, key) {
  let prevented = false; focused = clicked = '';
  handle({target, key, preventDefault(){prevented = true;}});
  return {prevented, focused, clicked};
}
assert.deepEqual(press(search, 'Enter'), {prevented:true, focused:'', clicked:'amy'});
assert.deepEqual(press(search, 'ArrowDown'), {prevented:true, focused:'amy', clicked:''});
assert.equal(press(cards[1], 'ArrowRight').focused, 'hfc');
assert.equal(press(cards[1], 'ArrowDown').focused, 'end'); // preserves original three-column grid
assert.equal(press(cards[7], 'ArrowUp').focused, 'amy');
assert.equal(press(cards[1], 'ArrowUp').focused, 'search');
document.dir = 'rtl'; assert.equal(press(cards[1], 'ArrowLeft').focused, 'hfc'); document.dir = 'ltr';
cards[1].hidden = true; assert.equal(press(search, 'ArrowDown').focused, 'hfc'); cards[1].hidden = false;
search.value = ''; assert.equal(press(search, 'Enter').clicked, '');
for (const card of cards) card.disabled = true;
assert.equal(press(search, 'Enter').clicked, '');
assert.equal(press(search, 'ArrowDown').focused, '');
console.log('PASS voice keyboard skips disabled matches and preserves grid columns');
