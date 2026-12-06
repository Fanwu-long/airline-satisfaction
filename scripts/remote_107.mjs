// Local-only SCOW driver for the 107 cluster. Uses the already logged-in WebVPN tab.
// Never exports cookies, tokens or passwords; all requests run inside that page.
import {readFile} from 'node:fs/promises';
import {basename, join} from 'node:path';

const CDP = 'http://127.0.0.1:9333/json/list';
const VPN_PREFIX = 'https://wvpn.ustc.edu.cn/https/77726476706e69737468656265737421a1a716d232237c53300d8db9d6562d';
const DIRECT = 'https://107.ustc.edu.cn';
const REMOTE = '/home/scc/pb25612046/reviewflow';

async function connect() {
  const list = await (await fetch(CDP, {signal: AbortSignal.timeout(5000)})).json();
  const page = list.find(x => x.type === 'page' && (x.url.startsWith(VPN_PREFIX + '/') || x.url.startsWith(DIRECT + '/')));
  if (!page) throw Error('SCOW tab not found; open the dashboard in the logged-in WebVPN browser');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, {once: true});
    ws.addEventListener('error', reject, {once: true});
  });
  let seq = 0;
  const pending = new Map();
  ws.addEventListener('message', event => {
    const data = JSON.parse(String(event.data));
    const entry = pending.get(data.id);
    if (!entry) return;
    clearTimeout(entry.timer);
    pending.delete(data.id);
    data.error ? entry.reject(Error(JSON.stringify(data.error))) : entry.resolve(data.result);
  });
  const command = (method, params = {}, timeout = 60000) => new Promise((resolve, reject) => {
    const id = ++seq;
    const timer = setTimeout(() => { pending.delete(id); reject(Error(method + ' timeout')); }, timeout);
    pending.set(id, {resolve, reject, timer});
    ws.send(JSON.stringify({id, method, params}));
  });
  const evaluate = async expression => {
    const result = await command('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true}, 120000);
    if (result.exceptionDetails) throw Error('Browser evaluation failed: ' + (result.exceptionDetails.exception?.description || result.exceptionDetails.text));
    return result.result?.value;
  };
  await command('Page.setWebLifecycleState', {state: 'active'}, 10000);
  const base = page.url.startsWith(VPN_PREFIX) ? VPN_PREFIX : DIRECT;
  const request = async (route, body) => {
    if (!route.startsWith('/api/')) throw Error('Non-API route');
    const options = {credentials: 'include', ...(body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})};
    return evaluate('(async()=>{const o=' + JSON.stringify(options) + ';o.signal=AbortSignal.timeout(60000);const r=await fetch(' + JSON.stringify(base + route) + ',o);const t=await r.text();let b;try{b=JSON.parse(t)}catch{b=t}return{status:r.status,body:b}})()');
  };
  const list3 = path => request('/api/file/list?cluster=training&path=' + encodeURIComponent(path));
  const text = path => request('/api/file/download?cluster=training&path=' + encodeURIComponent(path));
  const upload = async path => {
    const bytes = await readFile(path);
    if (bytes.length > 16 * 1024 * 1024) throw Error('Upload exceeds 16MiB: ' + path);
    const name = basename(path);
    return evaluate('(async()=>{const b=Uint8Array.from(atob(' + JSON.stringify(bytes.toString('base64')) + '),c=>c.charCodeAt(0));const f=new FormData();f.append("file",new Blob([b]),' + JSON.stringify(name) + ');const r=await fetch(' + JSON.stringify(base + '/api/file/upload?cluster=training&path=' + encodeURIComponent(join(REMOTE, path).replaceAll('\\', '/'))) + ',{method:"POST",credentials:"include",body:f,signal:AbortSignal.timeout(120000)});return{status:r.status,body:(await r.text()).slice(0,300)}})()');
  };
  return {request, list: list3, text, upload, close: () => ws.close(), url: page.url};
}

const FILES = [
  'src/reviewflow/__init__.py',
  'src/reviewflow/benchmark.py',
  'src/reviewflow/text_model.py',
  'research/reviewflow/banking77_sources.json',
  'data/external/banking77/train.csv',
  'data/external/banking77/test.csv',
  'data/external/banking77/categories.json',
  'scripts/train_banking77_transformer.py',
  'scripts/run_107_transformer.sbatch',
];

const BOOTSTRAP = 'mkdir -p $HOME/reviewflow/{src/reviewflow,research/reviewflow,data/external/banking77,scripts,results,logs} && ls -d $HOME/reviewflow/*';

async function preflight(s) {
  const jobs = await s.request('/api/job/getRunningJobs?cluster=training&userId=pb25612046');
  const home = await s.list('/home/scc/pb25612046');
  console.log(JSON.stringify({
    tab: s.url,
    jobsStatus: jobs.status,
    running: (jobs.body?.results || []).map(j => ({id: j.jobId, name: j.name, state: j.state})),
    homeStatus: home.status,
    hasReviewflow: JSON.stringify(home.body || '').includes('"reviewflow"'),
  }, null, 2));
}

async function main() {
  const action = process.argv[2];
  const s = await connect();
  try {
    if (action === 'preflight') return await preflight(s);
    if (action === 'bootstrap') {
      const request = {cluster: 'training', partition: 'Students', jobName: 'rf-bootstrap', nodeCount: 1, coreCount: 1, gpuCount: 0, memoryMB: 2048, maxTime: 5, account: 'stu', qos: 'qos_stu_default', workingDirectory: '/home/scc/pb25612046', output: '/home/scc/pb25612046/rf-bootstrap-%j.out', errorOutput: '/home/scc/pb25612046/rf-bootstrap-%j.err', save: false, command: BOOTSTRAP};
      const result = await s.request('/api/job/submitJob', request);
      console.log(JSON.stringify(result, null, 2));
      return;
    }
    if (action === 'upload') {
      for (const path of FILES) {
        const result = await s.upload(path);
        console.log(path, result.status, String(result.body).slice(0, 120));
        if (result.status < 200 || result.status >= 300) process.exitCode = 1;
      }
      return;
    }
    if (action === 'submit') {
      const command = 'cd $HOME/reviewflow && sbatch scripts/run_107_transformer.sbatch';
      const request = {cluster: 'training', partition: 'Students', jobName: 'rf-submit-sbatch', nodeCount: 1, coreCount: 1, gpuCount: 0, memoryMB: 1024, maxTime: 5, account: 'stu', qos: 'qos_stu_default', workingDirectory: '/home/scc/pb25612046', output: '/home/scc/pb25612046/rf-submit-%j.out', errorOutput: '/home/scc/pb25612046/rf-submit-%j.err', save: false, command};
      console.log(JSON.stringify(await s.request('/api/job/submitJob', request), null, 2));
      return;
    }
    if (action === 'status') {
      const jobs = await s.request('/api/job/getAllJobs?cluster=training&userId=pb25612046&startTime=' + (Date.now() - 6 * 3600 * 1000));
      const rows = (jobs.body?.results || []).filter(j => String(j.name).startsWith('reviewflow') || String(j.name).startsWith('rf-'));
      console.log(JSON.stringify(rows.map(j => ({id: j.jobId, name: j.name, state: j.state, time: j.runningOrQueueTime})), null, 2));
      return;
    }
    if (action === 'logs') {
      const name = process.argv[3];
      if (!name || !/^[A-Za-z0-9._-]+\.(out|err)$/.test(name)) throw Error('Pass a log file name');
      console.log((await s.text(REMOTE + '/logs/' + name)).body);
      return;
    }
    if (action === 'results') {
      console.log((await s.text(REMOTE + '/results/transformer_results.json')).body);
      return;
    }
    throw Error('Usage: preflight | bootstrap | upload | submit | status | logs <file> | results');
  } finally {
    s.close();
  }
}

await main();
