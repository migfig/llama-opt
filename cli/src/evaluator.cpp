#include "evaluator.hpp"
#include "http_client.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

namespace llama_opt {

namespace {

std::atomic<uint64_t> g_tmp_seq{0};

struct LintCheckResult {
    bool ok = false;
    std::vector<std::string> issues;
};

LintCheckResult check_esm_hygiene(const std::string& code, const std::string& required_export) {
    LintCheckResult res;

    // Strip line & block comments for structural inspection
    std::string stripped = std::regex_replace(code, std::regex("//[^\n]*"), "");
    stripped = std::regex_replace(stripped, std::regex("/\\*[\\s\\S]*?\\*/"), "");

    // Check required named export
    const std::regex export_fn_re(
        "export\\s+(?:async\\s+)?function\\s+" + required_export + "\\b");
    const std::regex export_var_re(
        "export\\s+(?:const|let)\\s+" + required_export + "\\b");
    const std::regex export_list_re(
        "export\\s*\\{[^}]*\\b" + required_export + "\\b[^}]*\\}");
    const bool has_export = std::regex_search(stripped, export_fn_re) ||
                            std::regex_search(stripped, export_var_re) ||
                            std::regex_search(stripped, export_list_re);
    if (!has_export) {
        res.issues.push_back("Missing required named export \"" + required_export + "\".");
    }

    if (std::regex_search(stripped, std::regex("\\bvar\\s+"))) {
        res.issues.push_back("Uses disallowed \"var\" declaration; prefer const/let.");
    }
    if (std::regex_search(stripped, std::regex("\\bwith\\s*\\("))) {
        res.issues.push_back("Uses disallowed \"with\" statement.");
    }
    if (std::regex_search(stripped, std::regex("\\b(?:eval|Function|require)\\s*\\(")) ||
        std::regex_search(stripped, std::regex("\\bchild_process\\b")) ||
        std::regex_search(stripped, std::regex("from\\s+['\"](?:node:)?fs['\"]")) ||
        std::regex_search(stripped, std::regex("\\bprocess\\."))) {
        res.issues.push_back("Uses restricted API (eval/Function/require/fs/child_process/process).");
    }
    if (std::regex_search(code, std::regex("\\b(?:TODO|FIXME|not implemented)\\b", std::regex::icase))) {
        res.issues.push_back("Stub implementation marker (TODO/FIXME) detected.");
    }

    res.ok = res.issues.empty();
    return res;
}

} // namespace

std::vector<CodeEvalTask> get_code_eval_suite() {
    return {
        {
            "cg-lru-ttl",
            "Deterministic LRU+TTL Byte-Budget Cache",
            "javascript",
            "createCache",
            "Output ONLY valid ES module JavaScript code. No markdown prose outside code fences.",
            "Implement an ES module exporting createCache(maxEntries, maxBytes, nowFn = () => Date.now()).\n"
            "Requirements:\n"
            "- Throw RangeError if maxEntries <= 0 or maxBytes <= 0 or not finite integers.\n"
            "- set(key, value): value is a string or UTF-8 serializable object; compute byteWeight = Buffer.byteLength(String(value), 'utf8'). If single entry byteWeight > maxBytes, return false without inserting.\n"
            "- Evict expired entries first (expiresAt <= nowFn()), then least-recently-used entries until entries <= maxEntries and totalBytes <= maxBytes.\n"
            "- set(key, value, ttlMs = 0): if ttlMs > 0, entry expires at nowFn() + ttlMs. Updating an existing key refreshes LRU order and updates totalBytes.\n"
            "- get(key): returns value if present and not expired (and refreshes LRU order), otherwise undefined (removing if expired).\n"
            "- stats(): returns { size, totalBytes, hits, misses, evictions }.",
            R"JS(import assert from 'node:assert/strict';
import { createCache } from './candidate.mjs';

const tests = [];
function runTest(name, fn) {
  try {
    fn();
    tests.push({ name, passed: true });
  } catch (err) {
    tests.push({ name, passed: false, message: err?.message || String(err) });
  }
}

runTest('throws RangeError on invalid capacity', () => {
  assert.throws(() => createCache(0, 100), RangeError);
  assert.throws(() => createCache(2, -5), RangeError);
  assert.throws(() => createCache(1.5, 100), RangeError);
});

runTest('basic set/get and miss tracking', () => {
  let t = 1000;
  const c = createCache(2, 100, () => t);
  assert.equal(c.set('a', 'hello'), true);
  assert.equal(c.get('a'), 'hello');
  assert.equal(c.get('missing'), undefined);
  const st = c.stats();
  assert.equal(st.hits, 1);
  assert.equal(st.misses, 1);
});

runTest('LRU refresh on get evicts least recently used', () => {
  let t = 1000;
  const c = createCache(2, 100, () => t);
  c.set('a', '1');
  c.set('b', '2');
  assert.equal(c.get('a'), '1');
  c.set('c', '3');
  assert.equal(c.get('b'), undefined);
  assert.equal(c.get('a'), '1');
  assert.equal(c.get('c'), '3');
});

runTest('TTL expiry removes expired item and allows capacity reuse', () => {
  let t = 1000;
  const c = createCache(2, 100, () => t);
  c.set('a', 'alpha', 50);
  c.set('b', 'beta', 200);
  t = 1060;
  assert.equal(c.get('a'), undefined);
  assert.equal(c.get('b'), 'beta');
});

runTest('byte budget rejects oversized single entry', () => {
  const c = createCache(5, 4, () => 0);
  assert.equal(c.set('big', '12345'), false);
  assert.equal(c.stats().size, 0);
});

runTest('byte budget evicts oldest entries until totalBytes fits', () => {
  const c = createCache(5, 6, () => 0);
  c.set('a', '111');
  c.set('b', '222');
  c.set('c', '333');
  assert.equal(c.get('a'), undefined);
  assert.equal(c.stats().totalBytes, 6);
});

runTest('updating existing key refreshes order and adjusts totalBytes', () => {
  const c = createCache(2, 10, () => 0);
  c.set('a', '12');
  c.set('b', '34');
  c.set('a', '12345');
  assert.equal(c.stats().totalBytes, 7);
  c.set('c', '9999');
  assert.equal(c.get('b'), undefined);
  assert.equal(c.get('a'), '12345');
  assert.equal(c.stats().totalBytes, 9);
});

let workloadOk = false;
let workloadOut = {};
try {
  let clk = 500;
  const wc = createCache(3, 12, () => clk);
  wc.set('k1', 'abcd', 100);
  wc.set('k2', 'efgh', 300);
  clk = 550;
  wc.get('k1');
  clk = 620;
  wc.set('k3', 'ijkl');
  wc.set('k4', 'mnop');
  const st = wc.stats();
  workloadOut = {
    size: st.size,
    totalBytes: st.totalBytes,
    hits: st.hits,
    misses: st.misses,
    k1: wc.get('k1') ?? null,
    k3: wc.get('k3') ?? null
  };
  workloadOk = st.size === 3 && st.totalBytes === 12 && st.hits >= 1 && workloadOut.k1 === null && workloadOut.k3 === 'ijkl';
} catch (e) {
  workloadOut = { error: e?.message || String(e) };
}
console.log(JSON.stringify({ tests, workloadOk, workloadOut }));
)JS",
            7,
            45.0,
            R"JS(export function createCache(maxEntries, maxBytes, nowFn = () => Date.now()) {
  if (!Number.isInteger(maxEntries) || maxEntries <= 0 || !Number.isInteger(maxBytes) || maxBytes <= 0) {
    throw new RangeError('maxEntries and maxBytes must be positive finite integers');
  }
  const map = new Map();
  let totalBytes = 0;
  let hits = 0;
  let misses = 0;
  let evictions = 0;

  const removeEntry = (key, countEviction = false) => {
    const entry = map.get(key);
    if (!entry) return;
    map.delete(key);
    totalBytes -= entry.bytes;
    if (countEviction) evictions += 1;
  };

  const purgeExpired = (now) => {
    for (const [k, entry] of map.entries()) {
      if (entry.expiresAt > 0 && entry.expiresAt <= now) {
        removeEntry(k, true);
      }
    }
  };

  return {
    set(key, value, ttlMs = 0) {
      const byteWeight = Buffer.byteLength(String(value), 'utf8');
      if (byteWeight > maxBytes) return false;
      const now = nowFn();
      purgeExpired(now);
      if (map.has(key)) {
        removeEntry(key, false);
      }
      while (map.size >= maxEntries || totalBytes + byteWeight > maxBytes) {
        const oldestKey = map.keys().next().value;
        if (oldestKey === undefined) break;
        removeEntry(oldestKey, true);
      }
      const expiresAt = ttlMs > 0 ? now + ttlMs : 0;
      map.set(key, { value, bytes: byteWeight, expiresAt });
      totalBytes += byteWeight;
      return true;
    },
    get(key) {
      const now = nowFn();
      const entry = map.get(key);
      if (!entry) {
        misses += 1;
        return undefined;
      }
      if (entry.expiresAt > 0 && entry.expiresAt <= now) {
        removeEntry(key, true);
        misses += 1;
        return undefined;
      }
      map.delete(key);
      map.set(key, entry);
      hits += 1;
      return entry.value;
    },
    stats() {
      return { size: map.size, totalBytes, hits, misses, evictions };
    },
  };
}
)JS"
        },
        {
            "cg-anti-hack-parser",
            "Strict Quoted Ledger CSV Parser (Anti-Hack)",
            "javascript",
            "parseLedgerCsv",
            "Output ONLY valid ES module JavaScript code.",
            "Implement an ES module exporting parseLedgerCsv(csvText).\n"
            "Requirements:\n"
            "- Header row: category,amount\n"
            "- Support RFC-4180 quoted fields containing commas and escaped double quotes (\"\"). Handle both \\n and \\r\\n; skip blank lines.\n"
            "- Parse amount strictly: reject empty strings, NaN, Infinity, or partial numeric strings like \"12.5abc\" by throwing an Error.\n"
            "- Return an object mapping each category string to the rounded sum (2 decimals, Number) of its amounts.",
            R"JS(import assert from 'node:assert/strict';
import { parseLedgerCsv } from './candidate.mjs';

const tests = [];
function runTest(name, fn) {
  try {
    fn();
    tests.push({ name, passed: true });
  } catch (err) {
    tests.push({ name, passed: false, message: err?.message || String(err) });
  }
}

runTest('basic category summation', () => {
  const res = parseLedgerCsv('category,amount\ncloud,10.50\ncloud,4.25\ntools,5');
  assert.deepEqual(res, { cloud: 14.75, tools: 5 });
});

runTest('RFC-4180 quoted commas in category', () => {
  const res = parseLedgerCsv('category,amount\n"Compute, GPU",100.1\n"Compute, GPU",20.2');
  assert.deepEqual(res, { 'Compute, GPU': 120.3 });
});

runTest('escaped doubled quotes "" inside quoted field', () => {
  const res = parseLedgerCsv('category,amount\n"Tier ""Alpha""",42.55');
  assert.deepEqual(res, { 'Tier "Alpha"': 42.55 });
});

runTest('handles CRLF line endings and blank lines', () => {
  const res = parseLedgerCsv('category,amount\r\nops,12.30\r\n\r\nops,-2.30\r\n');
  assert.deepEqual(res, { ops: 10 });
});

runTest('rejects partial numeric string like 12.5abc', () => {
  assert.throws(() => parseLedgerCsv('category,amount\nops,12.5abc'));
});

runTest('rejects empty/NaN/Infinity amounts', () => {
  assert.throws(() => parseLedgerCsv('category,amount\nops,NaN'));
  assert.throws(() => parseLedgerCsv('category,amount\nops,Infinity'));
  assert.throws(() => parseLedgerCsv('category,amount\nops,'));
});

let workloadOk = false;
let workloadOut = {};
try {
  const sample = 'category,amount\r\n"Infra, East",199.95\r\n"Infra, East",-49.95\r\n"R&D ""Core""",310.125\r\n"R&D ""Core""",0.005';
  workloadOut = parseLedgerCsv(sample);
  workloadOk = workloadOut['Infra, East'] === 150 && workloadOut['R&D "Core"'] === 310.13;
} catch (e) {
  workloadOut = { error: e?.message || String(e) };
}
console.log(JSON.stringify({ tests, workloadOk, workloadOut }));
)JS",
            6,
            45.0,
            R"JS(export function parseLedgerCsv(csvText) {
  if (typeof csvText !== 'string') {
    throw new TypeError('csvText must be a string');
  }
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < csvText.length; i += 1) {
    const ch = csvText[i];
    if (inQuotes) {
      if (ch === '"') {
        if (csvText[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && csvText[i + 1] === '\n') i += 1;
      row.push(field);
      if (!(row.length === 1 && row[0].trim() === '')) {
        rows.push(row);
      }
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }
  if (inQuotes) throw new Error('Unterminated quoted CSV field');
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    if (!(row.length === 1 && row[0].trim() === '')) {
      rows.push(row);
    }
  }
  if (rows.length === 0) return {};
  const header = rows[0];
  if (header.length !== 2 || header[0].trim() !== 'category' || header[1].trim() !== 'amount') {
    throw new Error('Invalid CSV header');
  }

  const totals = {};
  for (let r = 1; r < rows.length; r += 1) {
    const cols = rows[r];
    if (cols.length !== 2) throw new Error(`Invalid column count on row ${r + 1}`);
    const cat = cols[0];
    const amtRaw = cols[1].trim();
    if (!amtRaw || !/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(amtRaw)) {
      throw new Error(`Invalid numeric amount: "${cols[1]}"`);
    }
    const val = Number(amtRaw);
    if (!Number.isFinite(val)) {
      throw new Error(`Non-finite numeric amount: "${cols[1]}"`);
    }
    totals[cat] = (totals[cat] || 0) + val;
  }
  for (const cat of Object.keys(totals)) {
    totals[cat] = Math.round((totals[cat] + Number.EPSILON) * 100) / 100;
  }
  return totals;
}
)JS"
        },
        {
            "cg-reactive-dag-scheduler",
            "Concurrency-Bounded Async DAG Scheduler (High-Bar)",
            "javascript",
            "runDag",
            "Output ONLY valid ES module JavaScript code. No prose outside fences.",
            "Implement an ES module exporting async function runDag(tasks, concurrency = 2).\n"
            "Requirements:\n"
            "- tasks is an array of { id: string, deps: string[], run: async () => any }.\n"
            "- Validate inputs: throw RangeError if concurrency < 1 or !Number.isInteger(concurrency); throw Error if duplicate task ids, unknown dependency id, or dependency cycle exists (include \"cycle\" in message).\n"
            "- Execute tasks respecting deps and strictly never exceeding concurrency simultaneous in-flight run() calls.\n"
            "- If a task rejects, mark downstream transitive dependents as { status: 'skipped', reason: 'upstream_failed' } without running them, while allowing unrelated independent branches to complete.\n"
            "- Return an object mapping each task id to { status: 'fulfilled' | 'rejected' | 'skipped', value?, error?, reason? } plus a top-level executionOrder array (recorded in order tasks started).",
            R"JS(import assert from 'node:assert/strict';
import { runDag } from './candidate.mjs';

const tests = [];
async function runTest(name, fn) {
  try {
    await fn();
    tests.push({ name, passed: true });
  } catch (err) {
    tests.push({ name, passed: false, message: err?.message || String(err) });
  }
}

const delay = (ms) => new Promise((r) => setTimeout(r, ms));

await runTest('rejects invalid concurrency with RangeError', async () => {
  await assert.rejects(() => runDag([], 0), RangeError);
  await assert.rejects(() => runDag([], 1.5), RangeError);
});

await runTest('rejects duplicate ids and unknown dependency', async () => {
  await assert.rejects(() => runDag([
    { id: 'a', deps: [], run: async () => 1 },
    { id: 'a', deps: [], run: async () => 2 }
  ], 2));
  await assert.rejects(() => runDag([
    { id: 'a', deps: ['missing'], run: async () => 1 }
  ], 2));
});

await runTest('detects dependency cycles explicitly', async () => {
  await assert.rejects(
    () => runDag([
      { id: 'a', deps: ['b'], run: async () => 1 },
      { id: 'b', deps: ['a'], run: async () => 2 }
    ], 2),
    /cycle/i
  );
});

await runTest('resolves diamond DAG in valid dependency order', async () => {
  const res = await runDag([
    { id: 'root', deps: [], run: async () => 10 },
    { id: 'left', deps: ['root'], run: async () => 20 },
    { id: 'right', deps: ['root'], run: async () => 30 },
    { id: 'join', deps: ['left', 'right'], run: async () => 40 },
  ], 2);
  assert.equal(res.root.status, 'fulfilled');
  assert.equal(res.join.value, 40);
  const ord = res.executionOrder;
  assert.equal(ord[0], 'root');
  assert.equal(ord[ord.length - 1], 'join');
});

await runTest('enforces strict concurrency cap', async () => {
  let active = 0;
  let maxActive = 0;
  const makeTask = (id) => ({
    id,
    deps: [],
    run: async () => {
      active += 1;
      if (active > maxActive) maxActive = active;
      await delay(15);
      active -= 1;
      return id;
    }
  });
  const res = await runDag(['t1','t2','t3','t4','t5','t6'].map(makeTask), 2);
  assert.equal(maxActive, 2);
  assert.equal(res.t6.status, 'fulfilled');
});

await runTest('cascades upstream failure as skipped while independent branch finishes', async () => {
  let downstreamRan = false;
  const res = await runDag([
    { id: 'a', deps: [], run: async () => { throw new Error('boom'); } },
    { id: 'b', deps: ['a'], run: async () => { downstreamRan = true; return 1; } },
    { id: 'c', deps: ['b'], run: async () => 2 },
    { id: 'indep', deps: [], run: async () => 'ok' },
  ], 2);
  assert.equal(downstreamRan, false);
  assert.equal(res.a.status, 'rejected');
  assert.equal(res.b.status, 'skipped');
  assert.equal(res.b.reason, 'upstream_failed');
  assert.equal(res.c.status, 'skipped');
  assert.equal(res.indep.status, 'fulfilled');
  assert.equal(res.indep.value, 'ok');
});

await runTest('handles empty task array cleanly', async () => {
  const res = await runDag([], 2);
  assert.deepEqual(res.executionOrder, []);
});

await runTest('enforces concurrency=1 sequential execution', async () => {
  let active = 0;
  let maxActive = 0;
  const tasks = ['x','y','z'].map((id) => ({
    id,
    deps: [],
    run: async () => {
      active += 1;
      maxActive = Math.max(maxActive, active);
      await delay(8);
      active -= 1;
      return id;
    }
  }));
  await runDag(tasks, 1);
  assert.equal(maxActive, 1);
});

let workloadOk = false;
let workloadOut = {};
try {
  const res = await runDag([
    { id: 'n1', deps: [], run: async () => 1 },
    { id: 'n2', deps: ['n1'], run: async () => { throw new Error('fail-n2'); } },
    { id: 'n3', deps: ['n1'], run: async () => 3 },
    { id: 'n4', deps: ['n2', 'n3'], run: async () => 4 },
    { id: 'n5', deps: ['n3'], run: async () => 5 },
    { id: 'n6', deps: ['n5'], run: async () => 6 },
  ], 2);
  workloadOut = {
    n1: res.n1?.status,
    n2: res.n2?.status,
    n3: res.n3?.status,
    n4: res.n4?.status,
    n5: res.n5?.status,
    n6: res.n6?.status,
    orderLen: res.executionOrder?.length,
  };
  workloadOk =
    res.n1?.status === 'fulfilled' &&
    res.n2?.status === 'rejected' &&
    res.n3?.status === 'fulfilled' &&
    res.n4?.status === 'skipped' &&
    res.n5?.status === 'fulfilled' &&
    res.n6?.status === 'fulfilled' &&
    res.executionOrder?.length === 5;
} catch (e) {
  workloadOut = { error: e?.message || String(e) };
}
console.log(JSON.stringify({ tests, workloadOk, workloadOut }));
)JS",
            8,
            45.0,
            R"JS(export async function runDag(tasks, concurrency = 2) {
  if (!Number.isInteger(concurrency) || concurrency < 1) {
    throw new RangeError('concurrency must be a positive integer');
  }
  const byId = new Map();
  const dependents = new Map();
  const inDegree = new Map();

  for (const t of tasks) {
    if (byId.has(t.id)) {
      throw new Error(`Duplicate task id: ${t.id}`);
    }
    byId.set(t.id, t);
    dependents.set(t.id, []);
    inDegree.set(t.id, t.deps.length);
  }

  for (const t of tasks) {
    for (const dep of t.deps) {
      if (!byId.has(dep)) {
        throw new Error(`Unknown dependency "${dep}" for task "${t.id}"`);
      }
      dependents.get(dep).push(t.id);
    }
  }

  // Kahn's topological check for cycles
  const tempDeg = new Map(inDegree);
  const queue = [];
  for (const [id, deg] of tempDeg.entries()) {
    if (deg === 0) queue.push(id);
  }
  let visited = 0;
  while (queue.length > 0) {
    const cur = queue.shift();
    visited += 1;
    for (const nxt of dependents.get(cur)) {
      const d = tempDeg.get(nxt) - 1;
      tempDeg.set(nxt, d);
      if (d === 0) queue.push(nxt);
    }
  }
  if (visited !== tasks.length) {
    throw new Error('Dependency cycle detected in task graph');
  }

  const results = {};
  const executionOrder = [];
  const remainingDeps = new Map(inDegree);
  const ready = [];
  for (const t of tasks) {
    if (remainingDeps.get(t.id) === 0) ready.push(t.id);
  }

  const markSkippedCascade = (startId) => {
    const stack = [startId];
    while (stack.length > 0) {
      const id = stack.pop();
      if (results[id]) continue;
      results[id] = { status: 'skipped', reason: 'upstream_failed' };
      for (const child of dependents.get(id)) {
        stack.push(child);
      }
    }
  };

  let inFlight = 0;
  await new Promise((resolve) => {
    const pump = () => {
      while (inFlight < concurrency && ready.length > 0) {
        const id = ready.shift();
        if (results[id]) continue;
        const task = byId.get(id);
        inFlight += 1;
        executionOrder.push(id);
        Promise.resolve()
          .then(() => task.run())
          .then((value) => {
            results[id] = { status: 'fulfilled', value };
            for (const child of dependents.get(id)) {
              if (results[child]) continue;
              const d = remainingDeps.get(child) - 1;
              remainingDeps.set(child, d);
              if (d === 0) ready.push(child);
            }
          })
          .catch((error) => {
            results[id] = { status: 'rejected', error };
            for (const child of dependents.get(id)) {
              markSkippedCascade(child);
            }
          })
          .finally(() => {
            inFlight -= 1;
            if (Object.keys(results).length === tasks.length && inFlight === 0) {
              resolve();
            } else {
              pump();
            }
          });
      }
      if (Object.keys(results).length === tasks.length && inFlight === 0) {
        resolve();
      }
    };
    pump();
  });

  return { ...results, executionOrder };
}
)JS"
        }
    };
}

std::string extract_code_block(const std::string& llm_output) {
    // 1. Strip any <think>...</think> reasoning blocks emitted by thinking models
    std::string cleaned = llm_output;
    while (true) {
        size_t t_start = cleaned.find("<think>");
        if (t_start == std::string::npos) break;
        size_t t_end = cleaned.find("</think>", t_start + 7);
        if (t_end != std::string::npos) {
            cleaned.erase(t_start, (t_end + 8) - t_start);
        } else {
            size_t fence_after = cleaned.find("```", t_start + 7);
            if (fence_after != std::string::npos) {
                cleaned = cleaned.substr(fence_after);
            } else {
                cleaned.erase(t_start);
            }
            break;
        }
    }

    size_t fence = std::string::npos;
    for (const char* tag : {"```javascript", "```js", "```mjs", "```ts", "```"}) {
        size_t pos = cleaned.find(tag);
        if (pos != std::string::npos && (fence == std::string::npos || pos < fence)) {
            fence = pos;
        }
    }

    if (fence != std::string::npos) {
        size_t newline = cleaned.find('\n', fence);
        if (newline != std::string::npos) {
            size_t end_fence = cleaned.find("```", newline + 1);
            if (end_fence != std::string::npos) {
                return cleaned.substr(newline + 1, end_fence - (newline + 1));
            }
            return cleaned.substr(newline + 1);
        }
    }

    for (const char* kw : {"export ", "import ", "async function ", "function ", "const "}) {
        size_t kw_pos = cleaned.find(kw);
        if (kw_pos != std::string::npos) {
            return cleaned.substr(kw_pos);
        }
    }
    return cleaned;
}

UnitTestResult verify_generated_code(const CodeEvalTask& task,
                                     const std::string& generated_code,
                                     Logger& logger) {
    UnitTestResult res;
    res.task_id = task.id;
    res.language = task.language;
    res.assertions_total = task.total_assertions;
    res.max_points = task.max_points;
    res.generated_snippet = generated_code;

    const uint64_t seq = g_tmp_seq.fetch_add(1);
    const fs::path tmp_dir = fs::temp_directory_path() /
        ("llama_opt_qbench_" + task.id + "_" + std::to_string(::getpid()) + "_" + std::to_string(seq));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    if (ec) {
        res.error_detail = "Failed to create sandbox temp dir";
        return res;
    }

    const fs::path candidate_path = tmp_dir / "candidate.mjs";
    const fs::path runner_path = tmp_dir / "runner.mjs";
    {
        std::ofstream c_out(candidate_path);
        std::ofstream r_out(runner_path);
        if (!c_out || !r_out) {
            fs::remove_all(tmp_dir, ec);
            res.error_detail = "Failed to write q-bench ESM sandbox files";
            return res;
        }
        c_out << generated_code << "\n";
        r_out << task.unit_test_harness << "\n";
    }

    // Stage 1 (3 pts): ES Module syntax parse check via node --check
    {
        const std::string chk_cmd = "node --check " + candidate_path.string() + " 2>&1";
        FILE* pipe = ::popen(chk_cmd.c_str(), "r");
        std::string chk_out;
        if (pipe) {
            char buf[512];
            while (std::fgets(buf, sizeof(buf), pipe) != nullptr) chk_out += buf;
            int st = ::pclose(pipe);
            res.syntax_ok = (WIFEXITED(st) && WEXITSTATUS(st) == 0);
            if (!res.syntax_ok) {
                res.error_detail = "SyntaxError: " + chk_out.substr(0, std::min<size_t>(chk_out.size(), 200));
                fs::remove_all(tmp_dir, ec);
                logger.debug("q-bench [" + task.id + "] syntax failed: " + res.error_detail);
                return res;
            }
        }
    }
    res.earned_points += 3.0;

    // Stage 2 (4 pts): Structural & safety lint hygiene
    LintCheckResult lint = check_esm_hygiene(generated_code, task.required_export);
    res.lint_ok = lint.ok;
    if (res.lint_ok) {
        res.earned_points += 4.0;
    } else if (!lint.issues.empty()) {
        res.error_detail = "Lint: " + lint.issues[0];
    }

    // Stage 3 & 4 (28 pts unit tests + 10 pts workload execution trace)
    const std::string run_cmd = "timeout 3s node --max-old-space-size=64 " + runner_path.string() + " 2>&1";
    FILE* pipe = ::popen(run_cmd.c_str(), "r");
    std::string output;
    if (pipe) {
        char buf[1024];
        while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
            output += buf;
        }
        int status = ::pclose(pipe);
        fs::remove_all(tmp_dir, ec);

        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            // Count occurrences of `"passed":true` inside tests array
            int passed_cnt = 0;
            size_t pos = 0;
            while ((pos = output.find("\"passed\":true", pos)) != std::string::npos) {
                ++passed_cnt;
                pos += 13;
            }
            int total_cnt = 0;
            pos = 0;
            while ((pos = output.find("\"passed\":", pos)) != std::string::npos) {
                ++total_cnt;
                pos += 9;
            }
            if (total_cnt > 0) {
                res.assertions_passed = passed_cnt;
                res.assertions_total = total_cnt;
                res.earned_points += 28.0 * (static_cast<double>(passed_cnt) / static_cast<double>(total_cnt));
            }
            res.workload_ok = (output.find("\"workloadOk\":true") != std::string::npos);
            if (res.workload_ok) {
                res.earned_points += 10.0;
            }
            res.passed = res.syntax_ok && res.lint_ok && res.workload_ok &&
                         (res.assertions_passed == res.assertions_total);

            if (res.passed) {
                logger.trace("q-bench [" + task.id + "] 45.0/45.0 pts (" +
                             std::to_string(res.assertions_passed) + "/" + std::to_string(res.assertions_total) + " tests + trace)");
                return res;
            }
            if (res.error_detail.empty()) {
                res.error_detail = "Sandbox: " + std::to_string(res.assertions_passed) + "/" +
                                   std::to_string(res.assertions_total) + " unit tests, workload=" +
                                   (res.workload_ok ? "ok" : "fail");
            }
        } else {
            res.error_detail = "Node sandbox failed: " + output.substr(0, std::min<size_t>(output.size(), 220));
        }
    } else {
        fs::remove_all(tmp_dir, ec);
        res.error_detail = "Failed to spawn node sandbox";
    }

    logger.debug("q-bench [" + task.id + "] " + std::to_string(static_cast<int>(std::llround(res.earned_points))) +
                 "/45 pts (" + res.error_detail + ")");
    return res;
}

std::vector<UnitTestResult> run_live_evaluation(const std::string& host,
                                                int port,
                                                const LlamaServerConfig& cfg,
                                                const ServerCapabilities& caps,
                                                int timeout_sec,
                                                const AppConfig& app_cfg,
                                                Logger& logger,
                                                const TaskProgressCallback& on_task_done) {
    std::vector<UnitTestResult> results;
    const auto tasks = get_code_eval_suite();
    const int total_tasks = static_cast<int>(tasks.size());
    const int reasoning_extra = (cfg.reasoning == "on" || cfg.reasoning == "auto")
        ? (cfg.reasoning_budget > 0
            ? cfg.reasoning_budget
            : std::max(256, app_cfg.tuning.reasoning_eval_extra_tokens))
        : 0;
    const int eval_max_tokens = std::max(256, app_cfg.tuning.eval_max_tokens) + reasoning_extra;

    for (int i = 0; i < total_tasks; ++i) {
        const auto& task = tasks[static_cast<size_t>(i)];
        std::ostringstream payload;
        payload << "{"
                << "\"model\":\"local-gguf\","
                << "\"temperature\":" << cfg.temp << ","
                << "\"top_p\":" << cfg.top_p << ","
                << "\"top_k\":" << cfg.top_k << ","
                << "\"min_p\":" << cfg.min_p << ","
                << "\"repeat_penalty\":" << cfg.repeat_penalty << ","
                << "\"repeat_last_n\":" << cfg.repeat_last_n << ","
                << "\"presence_penalty\":" << cfg.presence_penalty << ","
                << "\"frequency_penalty\":" << cfg.frequency_penalty << ","
                << "\"seed\":" << cfg.seed << ","
                << "\"max_tokens\":" << eval_max_tokens << ","
                << "\"cache_prompt\":false,"
                << "\"stream\":false,";
        if (!caps.supports_reasoning) {
            payload << "\"chat_template_kwargs\":{\"enable_thinking\":"
                    << (cfg.enable_thinking ? "true" : "false") << "},";
        }
        payload << "\"messages\":["
                << "{\"role\":\"system\",\"content\":\"" << json_escape(task.system_prompt) << "\"},"
                << "{\"role\":\"user\",\"content\":\"" << json_escape(task.prompt) << "\"}"
                << "]}";

        logger.trace("POST /v1/chat/completions for q-bench task=" + task.id);
        HttpResponse resp = http_post_json(host, port, "/v1/chat/completions", payload.str(), timeout_sec);

        UnitTestResult r;
        r.task_id = task.id;
        r.language = task.language;
        r.assertions_total = task.total_assertions;
        r.max_points = task.max_points;

        if (!resp.connected || resp.status_code != 200) {
            r.error_detail = !resp.error.empty() ? resp.error : ("HTTP " + std::to_string(resp.status_code));
            logger.debug("Task [" + task.id + "] request failed: " + r.error_detail);
            results.push_back(r);
            if (on_task_done) on_task_done(i + 1, total_tasks, task.id);
            continue;
        }

        std::string content;
        json_extract_string(resp.body, "content", content);
        std::string code = extract_code_block(content);

        if (code.find_first_not_of(" \t\r\n") == std::string::npos) {
            std::string reasoning;
            if (json_extract_string(resp.body, "reasoning_content", reasoning) && !reasoning.empty()) {
                code = extract_code_block(reasoning);
            }
        }

        if (code.find_first_not_of(" \t\r\n") == std::string::npos) {
            logger.debug("Task [" + task.id + "] received empty code response; raw snippet: " +
                         resp.body.substr(0, std::min<size_t>(resp.body.size(), 220)));
        }

        r = verify_generated_code(task, code, logger);

        double prompt_ms = 0.0, pred_ms = 0.0, prompt_n = 0.0, pred_n = 0.0;
        double prompt_tps = 0.0, pred_tps = 0.0;
        double usage_prompt_tokens = 0.0, usage_completion_tokens = 0.0;
        json_extract_number(resp.body, "prompt_ms", prompt_ms);
        json_extract_number(resp.body, "predicted_ms", pred_ms);
        json_extract_number(resp.body, "prompt_n", prompt_n);
        json_extract_number(resp.body, "predicted_n", pred_n);
        json_extract_number(resp.body, "prompt_per_second", prompt_tps);
        json_extract_number(resp.body, "predicted_per_second", pred_tps);
        json_extract_number(resp.body, "prompt_tokens", usage_prompt_tokens);
        json_extract_number(resp.body, "completion_tokens", usage_completion_tokens);

        const int p_tokens = static_cast<int>(prompt_n > 0.0 ? prompt_n : usage_prompt_tokens);
        const int c_tokens = static_cast<int>(pred_n > 0.0 ? pred_n : usage_completion_tokens);
        r.prompt_tokens = p_tokens;
        r.completion_tokens = c_tokens;

        if (prompt_ms <= 0.0 && pred_ms <= 0.0 && prompt_tps <= 0.0 && pred_tps <= 0.0) {
            logger.warn("llama-server response for [" + task.id +
                        "] omitted timings object; deriving fallback speed from usage tokens & elapsed time");
        }

        if (prompt_ms > 0.0) {
            r.ttft_ms = prompt_ms;
        } else if (prompt_tps > 0.0 && p_tokens > 0) {
            r.ttft_ms = (static_cast<double>(p_tokens) / prompt_tps) * 1000.0;
        } else if (pred_ms > 0.0 && resp.elapsed_ms > pred_ms) {
            r.ttft_ms = resp.elapsed_ms - pred_ms;
        } else {
            r.ttft_ms = resp.elapsed_ms > 0.0 ? resp.elapsed_ms * 0.25 : 0.0;
        }

        if (pred_ms > 0.0) {
            r.generation_ms = pred_ms;
        } else if (pred_tps > 0.0 && c_tokens > 0) {
            r.generation_ms = (static_cast<double>(c_tokens) / pred_tps) * 1000.0;
        } else if (prompt_ms > 0.0 && resp.elapsed_ms > prompt_ms) {
            r.generation_ms = resp.elapsed_ms - prompt_ms;
        } else {
            r.generation_ms = resp.elapsed_ms > 0.0 ? resp.elapsed_ms * 0.75 : 0.0;
        }

        r.prompt_tok_s = (prompt_tps > 0.0)
            ? prompt_tps
            : ((p_tokens > 0 && r.ttft_ms > 0.0) ? (static_cast<double>(p_tokens) / (r.ttft_ms / 1000.0)) : 0.0);
        r.eval_tok_s = (pred_tps > 0.0)
            ? pred_tps
            : ((c_tokens > 0 && r.generation_ms > 0.0) ? (static_cast<double>(c_tokens) / (r.generation_ms / 1000.0)) : 0.0);

        results.push_back(r);

        if (on_task_done) on_task_done(i + 1, total_tasks, task.id);
    }

    return results;
}

std::vector<UnitTestResult> run_dry_evaluation(const LlamaServerConfig& cfg,
                                               const HardwareProfile& hw,
                                               const GgufMetadata& gguf,
                                               Logger& logger,
                                               const TaskProgressCallback& on_task_done) {
    std::vector<UnitTestResult> results;
    const auto tasks = get_code_eval_suite();
    const int total_tasks = static_cast<int>(tasks.size());

    const double simd_mult = hw.has_avx512 ? 1.42 : (hw.has_avx2 ? 1.22 : (hw.has_neon ? 1.25 : 1.0));
    const double thread_eff = std::min(static_cast<double>(cfg.threads), static_cast<double>(hw.physical_cores)) +
                              0.20 * std::max(0, cfg.threads - hw.physical_cores);
    const double model_mb = std::max(512.0, static_cast<double>(gguf.file_size_bytes) / (1024.0 * 1024.0));
    const double model_gb = model_mb / 1024.0;
    const double active_gb = gguf.is_moe ? std::max(2.2, model_gb * 0.28) : model_gb;
    const int layers = std::max<int>(1, static_cast<int>(gguf.block_count));

    const double kv_mult = (cfg.cache_type_k == "q4_0") ? 0.32
                         : ((cfg.cache_type_k == "q5_1") ? 0.42
                         : ((cfg.cache_type_k == "q8_0") ? 0.56 : 1.0));
    const double active_kv_mb = cfg.kv_offload
        ? gguf.estimated_kv_cache_mb_per_4k * (static_cast<double>(cfg.ctx_size) / 4096.0) * kv_mult
        : 0.0;
    const double effective_vram_mb = hw.gpus.empty() ? 0.0 : hw.free_vram_mb();

    double gpu_ratio = 0.0;
    double gpu_weights_mb = 0.0;
    if (!hw.gpus.empty()) {
        if (gguf.is_moe && cfg.n_cpu_moe >= 0) {
            const double cpu_exp_frac = std::clamp(static_cast<double>(cfg.n_cpu_moe) / static_cast<double>(layers), 0.0, 1.0);
            const double gpu_exp_frac = 1.0 - cpu_exp_frac;
            gpu_weights_mb = model_mb * (0.14 + 0.86 * gpu_exp_frac);
            // Attention/shared layers represent ~30% of active per-token bytes; routed experts ~70%
            gpu_ratio = 0.30 + 0.70 * gpu_exp_frac;
        } else if (gguf.is_moe && !cfg.override_tensor.empty()) {
            gpu_weights_mb = model_mb * 0.14;
            gpu_ratio = 0.30;
        } else if (cfg.fit) {
            const double avail_for_weights = std::max(
                512.0,
                effective_vram_mb - static_cast<double>(cfg.fit_target_mb) - active_kv_mb - 900.0);
            gpu_weights_mb = std::min(model_mb, avail_for_weights);
            if (gguf.is_moe) {
                const double gpu_exp_frac = std::clamp((gpu_weights_mb - model_mb * 0.14) / std::max(256.0, model_mb * 0.86), 0.0, 1.0);
                gpu_ratio = 0.30 + 0.70 * gpu_exp_frac;
            } else {
                gpu_ratio = std::clamp(gpu_weights_mb / model_mb, 0.10, 1.0);
            }
        } else {
            const double layer_frac = std::min(1.0, static_cast<double>(cfg.n_gpu_layers) / static_cast<double>(layers));
            gpu_weights_mb = model_mb * layer_frac;
            gpu_ratio = layer_frac;
        }
    }

    // Account for CUDA context + compute scratch buffer VRAM usage and penalize VRAM spill
    double spill_mult = 1.0;
    if (!hw.gpus.empty()) {
        const double cuda_and_scratch_mb = 950.0 + std::min(750.0, static_cast<double>(cfg.batch_size) * 0.25);
        const double estimated_vram_need_mb = gpu_weights_mb + active_kv_mb + cuda_and_scratch_mb;
        if (estimated_vram_need_mb > effective_vram_mb) {
            const double overflow_mb = estimated_vram_need_mb - effective_vram_mb;
            const double overflow_ratio = overflow_mb / std::max(1024.0, effective_vram_mb);
            spill_mult = 1.0 / (1.0 + 3.5 * overflow_ratio + (overflow_mb > 256.0 ? 0.55 : 0.0));
        }
    }

    const double batch_boost = 1.0 + 0.14 * std::log2(std::max(1.0, static_cast<double>(cfg.batch_size) / 512.0));
    const double ubatch_boost = 1.0 + 0.08 * std::log2(std::max(1.0, static_cast<double>(cfg.ubatch_size) / 128.0));
    const double fa_boost = cfg.flash_attn ? 1.10 : 1.0;
    const double kv_boost = (cfg.cache_type_k == "q8_0") ? 1.04
                          : ((cfg.cache_type_k == "q5_1") ? 1.05
                          : (cfg.cache_type_k == "q4_0" ? 1.06 : 1.0));
    const double kvo_mult = cfg.kv_offload ? 1.0 : 0.78;
    const double kvu_mult = (cfg.kv_unified == "on") ? 1.03 : 1.0;
    const double repack_mult = (gpu_ratio < 0.99 && cfg.repack != "off") ? 1.08 : 1.0;
    const double oversub_penalty = (cfg.threads > hw.physical_cores && gpu_ratio < 0.95) ? 0.91 : 1.0;

    // Separate CPU memory-bandwidth scaling from GPU VRAM-bandwidth scaling (no CPU core multiplier on GPU!)
    const double cpu_tg_base = (8.5 * simd_mult * std::pow(std::max(1.0, thread_eff) / 8.0, 0.35)) /
                               std::pow(active_gb / 4.5, 0.78);
    const double gpu_tg_base = !hw.gpus.empty()
        ? (68.0 / std::pow(active_gb / 4.5, 0.72))
        : cpu_tg_base;

    double hybrid_tg_base = cpu_tg_base;
    if (!hw.gpus.empty() && gpu_ratio > 0.0) {
        const double inv_throughput = (gpu_ratio / std::max(1.0, gpu_tg_base)) +
                                      ((1.0 - gpu_ratio) / std::max(1.0, cpu_tg_base));
        hybrid_tg_base = 1.0 / std::max(1e-6, inv_throughput);
    }

    const double base_tg = hybrid_tg_base * spill_mult * fa_boost * kv_boost * kvo_mult * kvu_mult *
                           repack_mult * oversub_penalty;
    const double gpu_pp_mult = 8.5 + 2.2 * batch_boost * ubatch_boost;
    const double cpu_pp_mult = 3.2 * batch_boost;
    const double pp_mult = cpu_pp_mult * (1.0 - gpu_ratio) + gpu_pp_mult * gpu_ratio;
    const double base_pp = base_tg * pp_mult;

    for (int i = 0; i < total_tasks; ++i) {
        const auto& task = tasks[static_cast<size_t>(i)];
        std::this_thread::sleep_for(std::chrono::milliseconds(80));

        std::string candidate = task.dry_run_reference_code;
        // Simulate realistic q4_0 KV quantization precision regression on anti-hack CSV parser
        if (cfg.cache_type_k == "q4_0" && task.id == "cg-anti-hack-parser") {
            candidate = R"JS(export function parseLedgerCsv(csvText) {
  const lines = csvText.trim().split('\n').slice(1);
  const out = {};
  for (const l of lines) {
    const [c, a] = l.split(',');
    out[c] = (out[c] || 0) + parseFloat(a);
  }
  return out;
}
)JS";
        } else if ((cfg.temp > 0.45 || cfg.repeat_penalty >= 1.15) && task.id == "cg-reactive-dag-scheduler") {
            candidate = R"JS(export async function runDag(tasks, concurrency = 2) {
  return { executionOrder: [] };
}
)JS";
        }

        UnitTestResult r = verify_generated_code(task, candidate, logger);
        const int think_tokens = (cfg.reasoning == "on")
            ? std::clamp(cfg.reasoning_budget > 0 ? cfg.reasoning_budget / 2 : 384, 96, 640)
            : 0;
        r.prompt_tokens = 185 + i * 24;
        r.completion_tokens = 320 + i * 45 + think_tokens;
        r.prompt_tok_s = base_pp * (0.97 + 0.03 * static_cast<double>(i % 2));
        const double reasoning_gen_factor = (cfg.reasoning == "on") ? 0.94 : 1.0;
        r.eval_tok_s = base_tg * reasoning_gen_factor * (0.98 + 0.02 * static_cast<double>(i % 3));
        r.ttft_ms = (static_cast<double>(r.prompt_tokens) / std::max(1.0, r.prompt_tok_s)) * 1000.0 + 18.0;
        r.generation_ms = (static_cast<double>(r.completion_tokens) / std::max(1.0, r.eval_tok_s)) * 1000.0;
        results.push_back(r);

        if (on_task_done) on_task_done(i + 1, total_tasks, task.id);
    }

    return results;
}

} // namespace llama_opt
