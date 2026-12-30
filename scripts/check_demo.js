/* Exercise the shipped app's real scripts with a small DOM test harness.
 * This checks data flow and event handling; it does not claim visual rendering.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(process.argv[2] || path.join(__dirname, '../StreetEasy_Rent_Explorer.html'), 'utf8');
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(match => match[1]);
const data = JSON.parse(scripts[0]);
const decode = value => value.replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const elements = new Map();
class Element {
  constructor(id, tag = 'div') { this.id = id; this.tag = tag; this._value = ''; this._html = ''; this.textContent = ''; this.checked = false; this.hidden = false; this.listeners = {}; }
  get value() { return this._value; }
  set value(value) { this._value = String(value); }
  get innerHTML() { return this._html; }
  set innerHTML(value) {
    this._html = String(value);
    for (const match of this._html.matchAll(/<([\w-]+)[^>]*\bid="([^"]+)"[^>]*>/g)) {
      if (!elements.has(match[2])) elements.set(match[2], new Element(match[2], match[1]));
    }
    if (this.tag === 'select') {
      const option = /<option value="([^"]*)">/.exec(this._html);
      this.value = option ? decode(option[1]) : '';
    }
  }
  addEventListener(name, callback) { (this.listeners[name] ||= []).push(callback); }
  dispatch(name) { for (const callback of this.listeners[name] || []) callback({preventDefault() {}}); }
}
for (const match of html.matchAll(/<([\w-]+)[^>]*\bid="([^"]+)"[^>]*>/g)) elements.set(match[2], new Element(match[2], match[1]));
elements.get('project-data').textContent = scripts[0];
const document = {getElementById(id) { const result = elements.get(id); assert.ok(result, `Missing element: ${id}`); return result; }};
const context = vm.createContext({document, Intl, console});
vm.runInContext(scripts[1], context, {filename: 'inference.js'});
vm.runInContext(scripts[2], context, {filename: 'app.js'});
const el = id => document.getElementById(id);
const initialEstimate = el('estimate').innerHTML;
assert.match(initialEstimate, /\$[\d,]+/);
assert.equal(el('status').textContent, 'Estimate updated.');
assert.match(el('comparables').innerHTML, /<table>/);
assert.equal(el('rows').textContent, '5,000');
assert.equal(el('test-mae').textContent, '$696');
el('asking_rent').value = 5000;
el('apartment-form').dispatch('input');
assert.match(el('estimate').innerHTML, /—/);
el('apartment-form').dispatch('submit');
assert.equal(el('asking-section').hidden, false);
assert.match(el('asking-comparison').innerHTML, /above|below/);
el('borough').value = 'Queens';
el('borough').dispatch('change');
assert.equal(el('status').textContent, 'Details changed. Update the estimate.');
el('apartment-form').dispatch('submit');
assert.equal(el('status').textContent, 'Estimate updated.');
assert.match(el('estimate-context').textContent, /Queens/);
el('size_sqft').value = -1;
el('apartment-form').dispatch('submit');
assert.match(el('status').textContent, /outside its valid range/);
assert.match(el('estimate').innerHTML, /—/);
el('reset').dispatch('click');
assert.equal(el('status').textContent, 'Estimate updated.');
assert.equal(el('estimate').innerHTML, initialEstimate);
assert.equal(el('asking-section').hidden, true);
const sparse = data.locations.find(row => row.n < 30);
if (sparse) {
  el('borough').value = sparse.borough; el('borough').dispatch('change');
  el('neighborhood').value = sparse.neighborhood; el('neighborhood').dispatch('change');
  el('apartment-form').dispatch('submit');
  assert.match(el('warnings').innerHTML, /only .* development listings/);
}
console.log(JSON.stringify({status: 'passed', checks: ['initial estimate', 'comparables', 'recorded metrics', 'asking-rent comparison', 'stale-result clearing', 'dependent location selectors', 'invalid input rejection', 'reset', 'sparse-location warning'], method: 'real shipped scripts in DOM harness; visual browser rendering not assessed'}));
