import express from 'express';
import {execFile, execFileSync, spawn} from 'child_process';
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';
import {promisify} from 'util';

const execFileAsync = promisify(execFile);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const CLI_DIR = path.resolve(__dirname, 'cli');
const CLI_BIN = path.join(CLI_DIR, 'llama-opt');
const CONFIG_PATH = path.resolve(__dirname, 'llama-opt.config.json');

const ALLOWED_SOURCE_FILES = [
  'Makefile',
  'README.md',
  'src/main.cpp',
  'src/types.hpp',
  'src/config.hpp',
  'src/config.cpp',
  'src/logger.hpp',
  'src/logger.cpp',
  'src/hardware.hpp',
  'src/hardware.cpp',
  'src/gguf.hpp',
  'src/gguf.cpp',
  'src/http_client.hpp',
  'src/http_client.cpp',
  'src/evaluator.hpp',
  'src/evaluator.cpp',
  'src/optimizer.hpp',
  'src/optimizer.cpp',
  'src/reporter.hpp',
  'src/reporter.cpp',
  'tests/test_suite.cpp',
];

interface AppConfigFile {
  paths?: {
    models_dir?: string;
    models_cache_file?: string;
    reports_dir?: string;
    llama_server_bin?: string;
  };
  defaults?: {
    host?: string;
    port?: number;
    ctx_size?: number;
    max_probes?: number;
    timeout_sec?: number;
    live_run_timeout_sec?: number;
    goal?: string;
    format?: string;
    verbosity?: number;
    seed?: number;
    parallel_slots?: number;
  };
  ui?: {
    default_verbosity?: number;
    context_options?: number[];
    model_presets?: string[];
  };
  auxiliary_discovery?: {
    subfolders?: string[];
    mmproj_tokens?: string[];
    lora_tokens?: string[];
    draft_tokens?: string[];
    draft_tensor_tokens?: string[];
    mtp_tensor_tokens?: string[];
    mtp_kv_suffixes?: string[];
    draft_max_block_count?: number;
    draft_auto_max_mb?: number;
    min_parent_match_score?: number;
    generic_tokens?: string[];
  };
  model_catalog_overrides?: {
    files?: Record<string, {role?: string; parent_model?: string}>;
  };
  [key: string]: unknown;
}

function loadAppConfig(): AppConfigFile {
  try {
    if (fs.existsSync(CONFIG_PATH)) {
      return JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8')) as AppConfigFile;
    }
  } catch {
    // Fall back to empty object if config file cannot be parsed
  }
  return {};
}

function saveAppConfig(cfg: AppConfigFile): void {
  fs.writeFileSync(CONFIG_PATH, JSON.stringify(cfg, null, 2) + '\n', 'utf8');
}

function sanitizeSafePath(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  return raw.replace(/[\x00-\x1f\x7f;$`&|<>]/g, '').trim().slice(0, 512);
}

function hasBinaryInPath(binName: string): boolean {
  const safe = sanitizeSafePath(binName);
  if (!safe) return false;
  try {
    if (safe.includes('/')) {
      fs.accessSync(safe, fs.constants.X_OK);
      return true;
    }
    execFileSync('which', [safe], {stdio: 'ignore'});
    return true;
  } catch {
    return false;
  }
}

interface ScannedFileEntry {
  path: string;
  filename: string;
  name: string;
  architecture: string;
  quantization: string;
  layers: number;
  is_moe: boolean;
  expert_count: number;
  size_mb: number;
  detected_role: string;
  effective_role: string;
  override_parent: string;
  resolved_parent: string;
  has_embedded_mtp: boolean;
  nextn_predict_layers: number;
  in_root: boolean;
}

interface ScannedModelEntry {
  path: string;
  filename: string;
  name: string;
  architecture: string;
  quantization: string;
  layers: number;
  is_moe: boolean;
  expert_count: number;
  size_mb: number;
  has_embedded_mtp: boolean;
  nextn_predict_layers: number;
  discovered_mmproj: string;
  discovered_draft: string;
  discovered_loras: string[];
}

interface ModelsCachePayload {
  dir: string;
  exists: boolean;
  models: ScannedModelEntry[];
  all_files?: ScannedFileEntry[];
  aux_files: {
    mmproj: string[];
    draft: string[];
    lora: string[];
  };
  cached_at?: string;
}

const DEFAULT_GENERIC_TOKENS = new Set([
  'gguf', 'ud', 'instruct', 'it', 'chat', 'thinking', 'f16', 'bf16', 'f32',
  'q2', 'q3', 'q4', 'q5', 'q6', 'q8', 'iq2', 'iq3', 'iq4', 'xl', 'xs', 'xxs',
  'mmproj', 'lora', 'adapter', 'draft', 'eagle', 'eagle3', 'speculator',
  'medusa', 'vision', 'proj', 'ggml', 'ckpt', 'weights',
]);

function tokenizeStem(filename: string, genericList?: string[]): string[] {
  const genericSet = genericList && genericList.length > 0
    ? new Set(genericList.map((g) => g.toLowerCase()))
    : DEFAULT_GENERIC_TOKENS;
  const low = filename.toLowerCase();
  const raw: string[] = [];
  let cur = '';
  for (let i = 0; i < low.length; i++) {
    const ch = low[i];
    const isAlnum = /[a-z0-9]/.test(ch);
    const isVerDot = ch === '.' && i > 0 && i + 1 < low.length && /\d/.test(low[i - 1]) && /\d/.test(low[i + 1]);
    if (isAlnum || isVerDot) {
      cur += ch;
    } else if (cur) {
      raw.push(cur);
      cur = '';
    }
  }
  if (cur) raw.push(cur);
  return raw.filter((t) => t.length >= 2 && !genericSet.has(t));
}

function isParamSizeToken(tok: string): boolean {
  return /^a?\d+(?:\.\d+)?b$/.test(tok);
}

function stemOverlapScore(baseTokens: string[], candTokens: string[], checkSizeConflict = true): number {
  if (checkSizeConflict) {
    const baseSizes = baseTokens.filter(isParamSizeToken);
    const candSizes = candTokens.filter(isParamSizeToken);
    if (baseSizes.length > 0 && candSizes.length > 0) {
      const anyMatch = baseSizes.some((b) => candSizes.includes(b));
      if (!anyMatch) return -100;
    }
  }
  let score = 0;
  for (const bt of baseTokens) {
    for (const ct of candTokens) {
      if (bt === ct) {
        score += isParamSizeToken(bt) ? 8 : 12;
      } else if (
        bt.length >= 4 &&
        ct.length >= 4 &&
        !isParamSizeToken(bt) &&
        !isParamSizeToken(ct) &&
        (bt.includes(ct) || ct.includes(bt))
      ) {
        score += 5;
      }
    }
  }
  return score;
}

function matchParentOverride(parentOverride: string, basePath: string, baseFilename: string): number {
  if (!parentOverride || parentOverride === 'auto') return -1;
  if (parentOverride === '*') return 1;
  if (parentOverride === 'none' || parentOverride === '__unassigned__') return 0;
  const ovFname = path.basename(parentOverride);
  if (parentOverride === basePath || parentOverride === baseFilename || ovFname === baseFilename) {
    return 1;
  }
  return 0;
}

function rebuildCatalogWithOverrides(cache: ModelsCachePayload, cfg: AppConfigFile): ModelsCachePayload {
  const allFiles = Array.isArray(cache.all_files) ? cache.all_files.map((f) => ({...f})) : [];
  const overrides = cfg.model_catalog_overrides?.files || {};
  const genericTokens = cfg.auxiliary_discovery?.generic_tokens;
  const minMatch = Math.max(1, Number(cfg.auxiliary_discovery?.min_parent_match_score ?? 10));

  for (const entry of allFiles) {
    const ov = overrides[entry.path] || overrides[entry.filename];
    entry.effective_role = ov?.role ? ov.role : entry.detected_role;
    entry.override_parent = ov?.parent_model || '';
    entry.resolved_parent = '';
  }

  const mmprojs: string[] = [];
  const drafts: string[] = [];
  const loras: string[] = [];
  const baseEntries: ScannedFileEntry[] = [];

  for (const entry of allFiles) {
    if (entry.effective_role === 'ignored') continue;
    if (entry.effective_role === 'mmproj') mmprojs.push(entry.path);
    else if (entry.effective_role === 'draft') drafts.push(entry.path);
    else if (entry.effective_role === 'lora') loras.push(entry.path);
    else if (entry.effective_role === 'model' && entry.in_root) baseEntries.push(entry);
  }

  const models: ScannedModelEntry[] = baseEntries.map((item) => {
    const baseTokens = tokenizeStem(item.filename, genericTokens);
    let bestMmprojScore = -1;
    let bestMmproj = '';
    let bestDraftScore = -1;
    let bestDraft = '';
    const loraCandidates: Array<{score: number; path: string}> = [];

    for (const cand of allFiles) {
      if (cand.path === item.path || cand.effective_role === 'ignored' || cand.effective_role === 'model') {
        continue;
      }
      const parentOv = matchParentOverride(cand.override_parent, item.path, item.filename);
      if (parentOv === 0) continue;

      const candTokens = tokenizeStem(cand.filename, genericTokens);
      const isDraftCand = cand.effective_role === 'draft';
      const overlap = stemOverlapScore(baseTokens, candTokens, !isDraftCand);
      if (parentOv !== 1 && overlap < minMatch) continue;

      if (cand.effective_role === 'mmproj') {
        const score = (parentOv === 1 ? 1000 : 0) + overlap + 5;
        if (score > bestMmprojScore) {
          bestMmprojScore = score;
          bestMmproj = cand.path;
        }
        if (!cand.resolved_parent) cand.resolved_parent = item.filename;
      } else if (cand.effective_role === 'lora') {
        const score = (parentOv === 1 ? 1000 : 0) + overlap + 5;
        loraCandidates.push({score, path: cand.path});
        if (!cand.resolved_parent) cand.resolved_parent = item.filename;
      } else if (cand.effective_role === 'draft') {
        const sameArch =
          Boolean(item.architecture) && cand.architecture.toLowerCase() === item.architecture.toLowerCase();
        const score = (parentOv === 1 ? 1000 : 0) + overlap + 15 + (sameArch ? 8 : 0);
        if (score > bestDraftScore) {
          bestDraftScore = score;
          bestDraft = cand.path;
        }
        if (!cand.resolved_parent) cand.resolved_parent = item.filename;
      }
    }

    loraCandidates.sort((a, b) => b.score - a.score);
    return {
      path: item.path,
      filename: item.filename,
      name: item.name,
      architecture: item.architecture,
      quantization: item.quantization,
      layers: item.layers,
      is_moe: item.is_moe,
      expert_count: item.expert_count,
      size_mb: item.size_mb,
      has_embedded_mtp: item.has_embedded_mtp,
      nextn_predict_layers: item.nextn_predict_layers,
      discovered_mmproj: bestMmproj,
      discovered_draft: bestDraft,
      discovered_loras: loraCandidates.map((l) => l.path),
    };
  });

  for (const entry of allFiles) {
    if (entry.override_parent) {
      entry.resolved_parent = entry.override_parent;
    }
  }

  return {
    dir: cache.dir,
    exists: cache.exists,
    models,
    all_files: allFiles,
    aux_files: {mmproj: mmprojs, draft: drafts, lora: loras},
    cached_at: new Date().toISOString(),
  };
}

function normalizeDirPath(dir: string): string {
  const trimmed = dir.trim();
  if (!trimmed) return '';
  try {
    return path.resolve(trimmed).replace(/\/+$/, '') || '/';
  } catch {
    return trimmed.replace(/\/+$/, '') || '/';
  }
}

function getModelsCachePath(cfg: AppConfigFile): string {
  const rel = sanitizeSafePath(cfg.paths?.models_cache_file) || './llama-opt.models-cache.json';
  return path.resolve(__dirname, rel);
}

function loadModelsCache(cachePath: string): ModelsCachePayload | null {
  try {
    if (!fs.existsSync(cachePath)) return null;
    const raw = JSON.parse(fs.readFileSync(cachePath, 'utf8')) as ModelsCachePayload;
    if (raw && typeof raw.dir === 'string' && Array.isArray(raw.models)) {
      return raw;
    }
  } catch {
    // Ignore invalid/corrupt cache file and allow re-scan
  }
  return null;
}

function saveModelsCache(cachePath: string, payload: ModelsCachePayload): void {
  try {
    fs.mkdirSync(path.dirname(cachePath), {recursive: true});
    fs.writeFileSync(cachePath, JSON.stringify(payload, null, 2) + '\n', 'utf8');
  } catch {
    // Non-fatal if cache cannot be written
  }
}

async function createApp() {
  const app = express();
  app.use(express.json());

  const initialCfg = loadAppConfig();
  const initialReportsRel = initialCfg.paths?.reports_dir || './reports';
  fs.mkdirSync(path.resolve(__dirname, initialReportsRel), {recursive: true});

  app.get('/api/config', (_req, res) => {
    const cfg = loadAppConfig();
    const reportsDir = cfg.paths?.reports_dir || './reports';
    const cache = loadModelsCache(getModelsCachePath(cfg));
    res.json({
      paths: {
        models_dir: cfg.paths?.models_dir || '',
        models_cache_file: cfg.paths?.models_cache_file || './llama-opt.models-cache.json',
        reports_dir: reportsDir,
        llama_server_bin: cfg.paths?.llama_server_bin || 'llama-server',
      },
      cached_models_dir: cache?.exists ? cache.dir : '',
      defaults: cfg.defaults || {},
      ui: cfg.ui || {},
      model_catalog_overrides: cfg.model_catalog_overrides || {files: {}},
    });
  });

  app.get('/api/cli/info', (req, res) => {
    const cfg = loadAppConfig();
    const binaryExists = fs.existsSync(CLI_BIN);
    const binToCheck = sanitizeSafePath(req.query.llamaServerBin) || cfg.paths?.llama_server_bin || 'llama-server';
    const llamaServerFound = hasBinaryInPath(binToCheck);
    res.json({
      binaryExists,
      llamaServerFound,
      language: 'C++20',
      compiler: 'g++ -std=c++20 -O3 -pthread',
      sourceFiles: ALLOWED_SOURCE_FILES.filter((rel) => fs.existsSync(path.join(CLI_DIR, rel))),
    });
  });

  app.get('/api/models', async (req, res) => {
    const cfg = loadAppConfig();
    const cachePath = getModelsCachePath(cfg);
    const cache = loadModelsCache(cachePath);
    const rescan = req.query.rescan === 'true' || req.query.rescan === '1';
    const requestedDir = sanitizeSafePath(req.query.dir ?? '');
    const dir = requestedDir || sanitizeSafePath(cfg.paths?.models_dir ?? '') || (cache?.exists ? cache.dir : '');

    if (!rescan && cache && cache.exists && Array.isArray(cache.models)) {
      if (!dir || normalizeDirPath(cache.dir) === normalizeDirPath(dir)) {
        res.json({
          ...cache,
          from_cache: true,
        });
        return;
      }
    }

    if (!dir) {
      res.json({
        dir: '',
        exists: false,
        models: [],
        aux_files: {mmproj: [], draft: [], lora: []},
        from_cache: false,
      });
      return;
    }
    if (!fs.existsSync(CLI_BIN)) {
      res.status(503).json({error: 'Compiled binary cli/llama-opt not found. Build it with make -C cli.'});
      return;
    }
    try {
      const {stdout} = await execFileAsync(
        CLI_BIN,
        ['--scan-models', dir, '--config', CONFIG_PATH],
        {cwd: __dirname, timeout: 120_000, maxBuffer: 16 * 1024 * 1024},
      );
      const trimmed = stdout.trim();
      if (!trimmed) {
        throw new Error('CLI returned empty output when scanning models directory.');
      }
      const parsed = JSON.parse(trimmed) as ModelsCachePayload;
      if (parsed.exists && Array.isArray(parsed.models)) {
        const cachedPayload: ModelsCachePayload = {
          dir: parsed.dir || dir,
          exists: true,
          models: parsed.models,
          all_files: Array.isArray(parsed.all_files) ? parsed.all_files : [],
          aux_files: parsed.aux_files || {mmproj: [], draft: [], lora: []},
          cached_at: new Date().toISOString(),
        };
        saveModelsCache(cachePath, cachedPayload);
        res.json({
          ...cachedPayload,
          from_cache: false,
        });
        return;
      }
      res.json({
        ...parsed,
        from_cache: false,
      });
    } catch (err) {
      const e = err as {killed?: boolean; stderr?: string; message?: string};
      const detail = e?.killed
        ? 'Directory scan timed out after 120s.'
        : e?.stderr?.trim() || e?.message || 'Failed to scan models directory';
      res.status(500).json({
        dir,
        exists: false,
        models: [],
        all_files: [],
        aux_files: {mmproj: [], draft: [], lora: []},
        from_cache: false,
        error: detail,
      });
    }
  });

  app.post('/api/models/overrides', async (req, res) => {
    const ALLOWED_ROLES = new Set(['', 'model', 'draft', 'mmproj', 'lora', 'ignored']);
    const body = req.body || {};
    const updatesRaw: Array<{key?: unknown; role?: unknown; parent_model?: unknown}> = Array.isArray(body.updates)
      ? body.updates
      : body.key
        ? [{key: body.key, role: body.role, parent_model: body.parent_model}]
        : [];

    if (updatesRaw.length === 0) {
      res.status(400).json({error: 'No override updates provided'});
      return;
    }

    const cfg = loadAppConfig();
    if (!cfg.model_catalog_overrides || typeof cfg.model_catalog_overrides !== 'object') {
      cfg.model_catalog_overrides = {files: {}};
    }
    if (!cfg.model_catalog_overrides.files || typeof cfg.model_catalog_overrides.files !== 'object') {
      cfg.model_catalog_overrides.files = {};
    }

    for (const item of updatesRaw) {
      const key = sanitizeSafePath(item.key);
      if (!key) continue;
      const role = typeof item.role === 'string' && ALLOWED_ROLES.has(item.role.trim()) ? item.role.trim() : '';
      const parentModel = sanitizeSafePath(item.parent_model);

      if (!role && !parentModel) {
        delete cfg.model_catalog_overrides.files[key];
      } else {
        const nextEntry: {role?: string; parent_model?: string} = {};
        if (role) nextEntry.role = role;
        if (parentModel) nextEntry.parent_model = parentModel;
        cfg.model_catalog_overrides.files[key] = nextEntry;
      }
    }

    try {
      saveAppConfig(cfg);
    } catch (err) {
      res.status(500).json({error: err instanceof Error ? err.message : 'Failed to write llama-opt.config.json'});
      return;
    }

    const cachePath = getModelsCachePath(cfg);
    const cache = loadModelsCache(cachePath);
    if (cache && cache.exists && Array.isArray(cache.all_files) && cache.all_files.length > 0) {
      const rebuilt = rebuildCatalogWithOverrides(cache, cfg);
      saveModelsCache(cachePath, rebuilt);
      res.json({
        ...rebuilt,
        from_cache: false,
        overrides: cfg.model_catalog_overrides.files,
      });
      return;
    }

    // If cache predates all_files and dir exists on disk, re-run CLI scan to populate all_files with updated config
    const targetDir = sanitizeSafePath(body.dir) || cache?.dir || sanitizeSafePath(cfg.paths?.models_dir);
    if (targetDir && fs.existsSync(CLI_BIN)) {
      try {
        const {stdout} = await execFileAsync(
          CLI_BIN,
          ['--scan-models', targetDir, '--config', CONFIG_PATH],
          {cwd: __dirname, timeout: 120_000, maxBuffer: 16 * 1024 * 1024},
        );
        const parsed = JSON.parse(stdout.trim()) as ModelsCachePayload;
        if (parsed.exists && Array.isArray(parsed.models)) {
          const updated: ModelsCachePayload = {
            ...parsed,
            cached_at: new Date().toISOString(),
          };
          saveModelsCache(cachePath, updated);
          res.json({
            ...updated,
            from_cache: false,
            overrides: cfg.model_catalog_overrides.files,
          });
          return;
        }
      } catch {
        // Fall through to returning updated overrides
      }
    }

    res.json({
      dir: targetDir || '',
      exists: Boolean(cache?.exists),
      models: cache?.models || [],
      all_files: cache?.all_files || [],
      aux_files: cache?.aux_files || {mmproj: [], draft: [], lora: []},
      from_cache: true,
      overrides: cfg.model_catalog_overrides.files,
    });
  });

  app.get('/api/cli/file', (req, res) => {
    const rel = String(req.query.path || '');
    if (!ALLOWED_SOURCE_FILES.includes(rel)) {
      res.status(400).json({error: 'Invalid or disallowed file path'});
      return;
    }
    const full = path.join(CLI_DIR, rel);
    if (!fs.existsSync(full)) {
      res.status(404).json({error: 'File not found'});
      return;
    }
    res.json({
      path: rel,
      content: fs.readFileSync(full, 'utf8'),
    });
  });

  function sanitizeReportFolderName(raw: unknown): string {
    if (typeof raw !== 'string') return '';
    const clean = raw.trim();
    if (!/^llama-opt-report-[a-zA-Z0-9._-]+$/.test(clean)) return '';
    if (clean.includes('..') || clean.includes('/') || clean.includes('\\')) return '';
    return clean;
  }

  function readReportBundleFromDir(reportsBaseDir: string, reportFolderName: string) {
    const files: Record<string, string> = {};
    if (reportFolderName) {
      const reportFull = path.join(reportsBaseDir, reportFolderName);
      const artifactNames = [
        'llama-server-config.json',
        'llama-server-config.yaml',
        'REPORT.md',
        'run-llama-server.sh',
        'llama-opt.log',
        'llama-opt.checkpoint.json',
      ];
      for (const fname of artifactNames) {
        const p = path.join(reportFull, fname);
        if (fs.existsSync(p)) {
          try {
            files[fname] = fs.readFileSync(p, 'utf8');
          } catch {
            // Ignore transient read errors
          }
        }
      }
    }
    const displayReportsBase = path.relative(__dirname, reportsBaseDir) || './reports';
    return {
      reportFolderName,
      reportPath: reportFolderName ? `${displayReportsBase}/${reportFolderName}` : displayReportsBase,
      files,
    };
  }

  app.get('/api/reports', (_req, res) => {
    const cfg = loadAppConfig();
    const reportsRel = cfg.paths?.reports_dir || './reports';
    const reportsBaseDir = path.resolve(__dirname, reportsRel);
    const displayReportsBase = path.relative(__dirname, reportsBaseDir) || './reports';

    if (!fs.existsSync(reportsBaseDir)) {
      res.json({reportsDir: displayReportsBase, reports: []});
      return;
    }

    const entries = fs
      .readdirSync(reportsBaseDir, {withFileTypes: true})
      .filter((e) => e.isDirectory() && e.name.startsWith('llama-opt-report-'))
      .map((e) => {
        const full = path.join(reportsBaseDir, e.name);
        const cpPath = path.join(full, 'llama-opt.checkpoint.json');
        const jsonPath = path.join(full, 'llama-server-config.json');
        const logPath = path.join(full, 'llama-opt.log');
        const stat = fs.statSync(full);

        let status = 'unknown';
        let dryRun = false;
        let model = '';
        let goal = 'balanced';
        let completedSteps = 0;
        let totalSteps = 0;
        let elapsedSec = 0;
        let updatedAt = new Date(stat.mtimeMs).toISOString();
        let hasCheckpoint = false;

        if (fs.existsSync(cpPath)) {
          try {
            const cp = JSON.parse(fs.readFileSync(cpPath, 'utf8')) as {
              status?: string;
              updated_at?: string;
              elapsed_sec?: number;
              total_steps?: number;
              options?: {model_path?: string; goal?: string; dry_run?: boolean};
              completed_probes?: unknown[];
            };
            hasCheckpoint = true;
            status = cp.status || 'partial';
            dryRun = Boolean(cp.options?.dry_run);
            model = cp.options?.model_path || '';
            goal = cp.options?.goal || 'balanced';
            completedSteps = Array.isArray(cp.completed_probes) ? cp.completed_probes.length : 0;
            totalSteps = Number(cp.total_steps) || completedSteps;
            elapsedSec = Number(cp.elapsed_sec) || 0;
            if (cp.updated_at) updatedAt = cp.updated_at;
          } catch {
            // Fall back to report JSON if checkpoint is malformed
          }
        }
        if (!hasCheckpoint && fs.existsSync(jsonPath)) {
          try {
            const rpt = JSON.parse(fs.readFileSync(jsonPath, 'utf8')) as {
              status?: string;
              generated_at?: string;
              dry_run?: boolean;
              optimization_goal?: string;
              completed_steps?: number;
              total_steps?: number;
              duration_sec?: number;
              model?: {path?: string; name?: string};
              probes?: unknown[];
            };
            status = rpt.status || 'completed';
            dryRun = Boolean(rpt.dry_run);
            model = rpt.model?.path || rpt.model?.name || '';
            goal = rpt.optimization_goal || 'balanced';
            completedSteps = rpt.completed_steps ?? (Array.isArray(rpt.probes) ? rpt.probes.length : 0);
            totalSteps = rpt.total_steps ?? completedSteps;
            elapsedSec = Number(rpt.duration_sec) || 0;
            if (rpt.generated_at) updatedAt = rpt.generated_at;
          } catch {
            // Ignore malformed JSON
          }
        }

        const hasLog = fs.existsSync(logPath);
        const hasReport = fs.existsSync(jsonPath);
        const resumable = hasCheckpoint && status !== 'completed';
        return {
          folder: e.name,
          path: `${displayReportsBase}/${e.name}`,
          status,
          dryRun,
          model,
          goal,
          completedSteps,
          totalSteps,
          elapsedSec,
          updatedAt,
          hasLog,
          hasReport,
          resumable,
          mtimeMs: stat.mtimeMs,
        };
      })
      .sort((a, b) => b.mtimeMs - a.mtimeMs)
      .slice(0, 30)
      .map(({mtimeMs: _omit, ...rest}) => rest);

    res.json({reportsDir: displayReportsBase, reports: entries});
  });

  app.get('/api/reports/:folder', (req, res) => {
    const folder = sanitizeReportFolderName(req.params.folder);
    if (!folder) {
      res.status(400).json({error: 'Invalid report folder name'});
      return;
    }
    const cfg = loadAppConfig();
    const reportsRel = cfg.paths?.reports_dir || './reports';
    const reportsBaseDir = path.resolve(__dirname, reportsRel);
    const full = path.join(reportsBaseDir, folder);
    if (!fs.existsSync(full) || !fs.statSync(full).isDirectory()) {
      res.status(404).json({error: 'Report folder not found'});
      return;
    }
    res.json(readReportBundleFromDir(reportsBaseDir, folder));
  });

  function prepareCliRun(body: Record<string, unknown>) {
    const cfg = loadAppConfig();
    const reportsRel = cfg.paths?.reports_dir || './reports';
    const reportsBaseDir = path.resolve(__dirname, reportsRel);
    fs.mkdirSync(reportsBaseDir, {recursive: true});

    const parseBoolFlag = (val: unknown, fallback: boolean): boolean => {
      if (typeof val === 'boolean') return val;
      if (typeof val === 'string') {
        const low = val.trim().toLowerCase();
        if (low === 'false' || low === '0' || low === 'no' || low === 'off') return false;
        if (low === 'true' || low === '1' || low === 'yes' || low === 'on') return true;
      }
      return fallback;
    };

    const verbosity = Math.max(0, Math.min(3, Number(body.verbosity ?? cfg.ui?.default_verbosity ?? 2)));
    const defaultBin = cfg.paths?.llama_server_bin || 'llama-server';
    const llamaServerBin = sanitizeSafePath(body.llamaServerBin || defaultBin) || defaultBin;
    const threads = body.threads ? Math.max(1, Math.min(256, Number(body.threads))) : 0;
    const cfgLiveTimeoutSec = Math.max(300, Number(cfg.defaults?.live_run_timeout_sec) || 14400);

    const resumeFolder = sanitizeReportFolderName(body.resumeFolder);
    if (resumeFolder) {
      const resumeFull = path.join(reportsBaseDir, resumeFolder);
      const cpFile = path.join(resumeFull, 'llama-opt.checkpoint.json');
      if (!fs.existsSync(cpFile)) {
        throw new Error(`Checkpoint not found in ${resumeFolder}`);
      }
      let cpDryRun = false;
      let cpMaxProbes = cfg.defaults?.max_probes || 8;
      try {
        const cpJson = JSON.parse(fs.readFileSync(cpFile, 'utf8')) as {
          total_steps?: number;
          options?: {dry_run?: boolean; max_probes?: number};
        };
        cpDryRun = Boolean(cpJson.options?.dry_run);
        cpMaxProbes = Number(cpJson.total_steps) || Number(cpJson.options?.max_probes) || cpMaxProbes;
      } catch {
        // Fall back to config defaults
      }
      const args: string[] = [
        '--config',
        CONFIG_PATH,
        '--resume',
        resumeFull,
        '--verbose',
        String(verbosity),
      ];
      if (llamaServerBin && (!cpDryRun || llamaServerBin !== defaultBin)) {
        args.push('--llama-server', llamaServerBin);
      }
      if (threads > 0) {
        args.push('--threads', String(threads));
      }
      return {
        args,
        dryRun: cpDryRun,
        maxProbes: cpMaxProbes,
        liveTimeoutMs: cpDryRun ? 30_000 : Math.max(cfgLiveTimeoutSec * 1000, cpMaxProbes * 900_000),
        reportsBaseDir,
        existingReports: new Set<string>(),
        targetReportFolder: resumeFolder,
        command: `./cli/llama-opt ${args.join(' ')}`,
      };
    }

    const defaultPreset = cfg.ui?.model_presets?.[0] || 'model.gguf';
    const modelsDir = sanitizeSafePath(body.modelsDir ?? cfg.paths?.models_dir ?? '');
    const rawModel = sanitizeSafePath(body.model || defaultPreset) || defaultPreset;

    const ctxSize = Math.max(128, Math.min(131072, Number(body.ctxSize) || cfg.defaults?.ctx_size || 8192));
    const maxProbes = Math.max(1, Math.min(12, Number(body.maxProbes) || cfg.defaults?.max_probes || 8));
    const goalList = ['balanced', 'throughput', 'latency', 'quality'];
    const goal = goalList.includes(String(body.goal)) ? String(body.goal) : (cfg.defaults?.goal || 'balanced');
    const fmtList = ['both', 'json', 'yaml'];
    const format = fmtList.includes(String(body.format)) ? String(body.format) : (cfg.defaults?.format || 'both');
    const dryRun = parseBoolFlag(body.dryRun, true);

    const useMmproj = parseBoolFlag(body.useMmproj, true);
    const useDraft = parseBoolFlag(body.useDraft, true);
    const useLora = parseBoolFlag(body.useLora, true);
    const useMtp = parseBoolFlag(body.useMtp, true);
    const mmprojPath = sanitizeSafePath(body.mmprojPath);
    const draftPath = sanitizeSafePath(body.draftPath);
    const loraPath = sanitizeSafePath(body.loraPath);

    let existingReports = new Set<string>();
    try {
      existingReports = new Set(
        fs.readdirSync(reportsBaseDir).filter((d) => d.startsWith('llama-opt-report-')),
      );
    } catch {
      // Ignore snapshot failure
    }

    const args: string[] = [
      '--config',
      CONFIG_PATH,
      '--model',
      rawModel,
      '--ctx-size',
      String(ctxSize),
      '--max-probes',
      String(maxProbes),
      '--goal',
      goal,
      '--format',
      format,
      '--verbose',
      String(verbosity),
      '--output-dir',
      reportsBaseDir,
      useMmproj ? '--use-mmproj' : '--no-mmproj',
      useDraft ? '--use-draft' : '--no-draft',
      useLora ? '--use-lora' : '--no-lora',
      useMtp ? '--use-mtp' : '--no-mtp',
    ];
    if (modelsDir) {
      args.push('--models-dir', modelsDir);
    }
    if (llamaServerBin && (!dryRun || llamaServerBin !== defaultBin)) {
      args.push('--llama-server', llamaServerBin);
    }
    if (threads > 0) {
      args.push('--threads', String(threads));
    }
    if (useMmproj && mmprojPath) {
      args.push('--mmproj', mmprojPath);
    }
    if (useDraft && draftPath) {
      args.push('--draft-model', draftPath);
    }
    if (useLora && loraPath) {
      args.push('--lora', loraPath);
    }
    if (dryRun) {
      args.push('--dry-run');
    }

    return {
      args,
      dryRun,
      maxProbes,
      liveTimeoutMs: dryRun ? 30_000 : Math.min(28_800_000, Math.max(cfgLiveTimeoutSec * 1000, maxProbes * 900_000)),
      reportsBaseDir,
      existingReports,
      targetReportFolder: '',
      command: `./cli/llama-opt ${args.join(' ')}`,
    };
  }

  function collectNewReportBundle(
    reportsBaseDir: string,
    existingReports: Set<string>,
    targetReportFolder = '',
  ) {
    let reportFolderName = targetReportFolder;
    try {
      if (!reportFolderName) {
        const allEntries = fs
          .readdirSync(reportsBaseDir)
          .filter((d) => d.startsWith('llama-opt-report-'));
        const newEntries = allEntries.filter((d) => !existingReports.has(d));
        if (newEntries.length > 0) {
          newEntries.sort((a, b) => {
            const ma = fs.statSync(path.join(reportsBaseDir, a)).mtimeMs;
            const mb = fs.statSync(path.join(reportsBaseDir, b)).mtimeMs;
            return mb - ma;
          });
          reportFolderName = newEntries[0];
        }
      }
    } catch {
      // Ignore read failure if run aborted
    }
    return readReportBundleFromDir(reportsBaseDir, reportFolderName);
  }

  function killChildTree(child: ReturnType<typeof spawn>) {
    if (!child.pid) return;
    try {
      process.kill(-child.pid, 'SIGTERM');
    } catch {
      try {
        child.kill('SIGTERM');
      } catch {
        // Ignore already exited
      }
    }
    setTimeout(() => {
      if (!child.pid) return;
      try {
        process.kill(-child.pid, 'SIGKILL');
      } catch {
        try {
          child.kill('SIGKILL');
        } catch {
          // Ignore already exited
        }
      }
    }, 1500);
  }

  app.post('/api/cli/run-stream', (req, res) => {
    if (!fs.existsSync(CLI_BIN)) {
      res.status(503).json({error: 'Compiled binary cli/llama-opt not found. Build it with make -C cli.'});
      return;
    }

    let runCfg: ReturnType<typeof prepareCliRun>;
    try {
      runCfg = prepareCliRun((req.body || {}) as Record<string, unknown>);
    } catch (err) {
      res.status(400).json({error: err instanceof Error ? err.message : 'Invalid CLI run parameters'});
      return;
    }

    res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const writeEvent = (payload: Record<string, unknown>) => {
      if (!res.writableEnded) {
        res.write(`${JSON.stringify(payload)}\n`);
      }
    };

    writeEvent({
      type: 'start',
      command: runCfg.command,
      dryRun: runCfg.dryRun,
    });

    const child = spawn(CLI_BIN, runCfg.args, {cwd: __dirname, detached: true});
    let finished = false;
    let timedOut = false;

    const timer = setTimeout(() => {
      timedOut = true;
      killChildTree(child);
    }, runCfg.liveTimeoutMs);

    const heartbeat = setInterval(() => {
      writeEvent({type: 'heartbeat', ts: Date.now()});
    }, 25_000);

    child.stdout.on('data', (chunk) => {
      writeEvent({type: 'chunk', stream: 'stdout', text: chunk.toString()});
    });
    child.stderr.on('data', (chunk) => {
      writeEvent({type: 'chunk', stream: 'stderr', text: chunk.toString()});
    });

    child.on('error', (err) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      clearInterval(heartbeat);
      writeEvent({type: 'chunk', stream: 'stderr', text: `\nProcess error: ${err.message}\n`});
      writeEvent({
        type: 'done',
        exitCode: 1,
        timedOut: false,
        dryRun: runCfg.dryRun,
        command: runCfg.command,
        reportFolderName: '',
        reportPath: runCfg.reportsBaseDir,
        files: {},
      });
      res.end();
    });

    res.on('close', () => {
      if (!finished) {
        clearTimeout(timer);
        clearInterval(heartbeat);
        killChildTree(child);
      }
    });

    child.on('close', (code) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      clearInterval(heartbeat);
      const bundle = collectNewReportBundle(
        runCfg.reportsBaseDir,
        runCfg.existingReports,
        runCfg.targetReportFolder,
      );
      writeEvent({
        type: 'done',
        exitCode: code ?? (timedOut ? 124 : 1),
        timedOut,
        dryRun: runCfg.dryRun,
        command: runCfg.command,
        reportFolderName: bundle.reportFolderName,
        reportPath: bundle.reportPath,
        files: bundle.files,
      });
      res.end();
    });
  });

  app.post('/api/cli/run', async (req, res) => {
    if (!fs.existsSync(CLI_BIN)) {
      res.status(503).json({error: 'Compiled binary cli/llama-opt not found. Build it with make -C cli.'});
      return;
    }

    let runCfg: ReturnType<typeof prepareCliRun>;
    try {
      runCfg = prepareCliRun((req.body || {}) as Record<string, unknown>);
    } catch (err) {
      res.status(400).json({error: err instanceof Error ? err.message : 'Invalid CLI run parameters'});
      return;
    }

    const child = spawn(CLI_BIN, runCfg.args, {cwd: __dirname, detached: true});
    let stdout = '';
    let stderr = '';

    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString();
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });

    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      killChildTree(child);
    }, runCfg.liveTimeoutMs);

    child.on('close', (code) => {
      clearTimeout(timer);
      const bundle = collectNewReportBundle(
        runCfg.reportsBaseDir,
        runCfg.existingReports,
        runCfg.targetReportFolder,
      );
      res.json({
        exitCode: code ?? (timedOut ? 124 : 1),
        timedOut,
        dryRun: runCfg.dryRun,
        command: runCfg.command,
        rawOutput: stdout + (stderr ? `\n${stderr}` : ''),
        reportFolderName: bundle.reportFolderName,
        reportPath: bundle.reportPath,
        files: bundle.files,
      });
    });
  });

  if (process.env.NODE_ENV !== 'production') {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  const server = app.listen(port, '0.0.0.0', () => {
    console.log(`llama-opt workbench listening on http://0.0.0.0:${port}`);
  });
  server.requestTimeout = 0;
  server.timeout = 0;
}

createApp();
