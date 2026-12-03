/** Check real inline JS with a minimal DOM; not a browser layout test. */
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const filename = process.argv[2] ?? 'research/experience_reliability/controlled_results/evidence.html';
const html = readFileSync(filename, 'utf8');
assert(!/<script[^>]+src=/i.test(html), 'No external script allowed');
assert(!/<link[^>]+href=/i.test(html), 'No external stylesheet allowed');
assert(!/\b(?:fetch|XMLHttpRequest|WebSocket)\s*\(/.test(html), 'No network calls allowed');
const dataMatch = html.match(/<script type="application\/json" id="evidence-data">([\s\S]*?)<\/script>/);
assert(dataMatch, 'Embedded evidence JSON missing');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x => x[1]);
assert.equal(scripts.length, 1);
const data = JSON.parse(dataMatch[1]);
const elements = Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(x => [x[1], {
  value: '', textContent: '', style: {}, addEventListener() {},
}]));
elements['evidence-data'].textContent = dataMatch[1];
elements.scenario.value = 'clean';
elements.cost.value = '0.05';
const context = vm.createContext({ document: { getElementById: id => {
  assert(elements[id], 'Missing DOM element: '+id); return elements[id];
}}, console });
vm.runInContext(scripts[0], context);
assert.equal(elements.coverage.textContent, 'Not selected');
const fmt=(v,d)=>Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
let checked=0, emptyCases=0;
for(const row of data.policies){
  for(const c of [0.01,0.05,0.2,0.5]){
    elements.scenario.value=row.scenario; elements.arm.value=row.arm;
    elements.policy.value=row.policy; elements.cost.value=String(c);
    vm.runInContext('update()', context);
    const cost=data.costs.find(x=>x.arm===row.arm && x.scenario===row.scenario && x.policy===row.policy && x.review_cost===c);
    assert(cost, 'Missing cost combination');
    assert.equal(elements.coverage.textContent,fmt(100*row.coverage_mean,1)+'%');
    assert.equal(elements.errors.textContent,fmt(row.accepted_errors_per_1000_mean,1));
    assert.equal(elements.reviews.textContent,fmt(row.reviews_per_1000_mean,1));
    assert.equal(elements.costvalue.textContent,fmt(cost.cost_per_record_mean,4));
    if(row.accepted_error_mean===null){
      assert(elements.detail.textContent.includes('accepted error: NA'));
      assert(elements.notice.textContent.includes('100% review'));
      assert.equal(row.review_fraction_mean,1);
      emptyCases++;
    }
    checked++;
  }
}
elements.arm.value=''; vm.runInContext('update()', context);
assert.equal(elements.costvalue.textContent,'Not selected');
console.log(JSON.stringify({passed:true,selector_combinations:checked,undefined_error_combinations:emptyCases,
  verification:'Actual inline JS with DOM stub; no browser layout or image inspection.',external_requests:0},null,2));
