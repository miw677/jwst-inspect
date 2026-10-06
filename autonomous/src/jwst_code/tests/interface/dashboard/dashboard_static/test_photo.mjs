import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

// Exercise the shipped button/status rendering independently of the full Dashboard chart runtime.
const source = fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/app.js', import.meta.url), 'utf8');
const start = source.indexOf('  const photo=child?.status.capture');
const end = source.indexOf('\n', source.indexOf("text('#ja-photo-status'", start));
assert.ok(start >= 0 && end > start);
const elements = {'#ja-take-photo': {}, '#ja-photo-status': {}};
const context = vm.createContext({elements, $: id => elements[id], text: (id, value) => {elements[id].textContent = value;}});
vm.runInContext(`function show(child,busy=false) {${source.slice(start, end)} }`, context);
const child = capture => ({status: {state: 'running', capture}});
context.show(child({available: true}));
assert.equal(elements['#ja-take-photo'].disabled, false);
context.show(child({available: true, busy: true}));
assert.equal(elements['#ja-take-photo'].disabled, true);
assert.match(elements['#ja-photo-status'].textContent, /Capturing/);
context.show(child({available: true, last_photo: {capture_id: '20261002_153045_27'}}));
assert.match(elements['#ja-photo-status'].textContent, /Saved: 20261002_153045_27/);
context.show(child({available: true, error: 'Camera failed'}));
assert.equal(elements['#ja-photo-status'].textContent, 'Camera failed');
context.show({status: {state: 'completed', capture: {available: true}}});
assert.equal(elements['#ja-take-photo'].disabled, true);
context.show(null);
assert.equal(elements['#ja-take-photo'].disabled, true);
assert.match(source, /ja-take-photo'\)\.addEventListener\('click',\(\)=>maneuver\('take_photo'\)\)/);
console.log('Manual photo button/status checks passed.');
