import React, {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {
  Check,
  Copy,
  Play,
  Square,
  Terminal,
  FileCode2,
  Cpu,
  SlidersHorizontal,
  ArrowUpDown,
  Moon,
  Sun,
  FolderSearch,
  RefreshCw,
  Layers,
  Eye,
  Code,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {AnsiLogViewer} from './components/AnsiLogViewer';

type ActiveSection = 'workbench' | 'catalog' | 'matrix' | 'artifacts' | 'source';
type ArtifactTab =
  | 'REPORT.md'
  | 'llama-server-config.json'
  | 'llama-server-config.yaml'
  | 'run-llama-server.sh'
  | 'llama-opt.log';
type ThemeMode = 'dark' | 'light';

interface ProbeEntry {
  id: string;
  label: string;
  threads: number;
  threads_batch: number;
  n_gpu_layers: number;
  fit?: boolean;
  fit_target_mb?: number;
  n_cpu_moe?: number;
  override_tensor?: string;
  batch_size: number;
  ubatch_size: number;
  flash_attn: boolean;
  cache_type_k: string;
  kv_offload?: boolean;
  kv_unified?: string;
  load_mode?: string;
  repack?: string;
  spec_type?: string;
  draft_model_path?: string;
  mmproj_path?: string;
  lora_path?: string;
  mlock: boolean;
  temp?: number;
  top_k?: number;
  min_p?: number;
  repeat_penalty?: number;
  reasoning?: string;
  reasoning_format?: string;
  reasoning_effort?: string;
  reasoning_budget?: number;
  server_started?: boolean;
  startup_ms?: number;
  failure_reason?: string;
  tests_passed: number;
  tests_total: number;
  earned_points?: number;
  max_points?: number;
  quality_score: number;
  avg_eval_tok_s: number;
  avg_prompt_tok_s: number;
  avg_ttft_ms: number;
  peak_memory_mb: number;
  efficiency_score: number;
  duration_sec: number;
  cli_args?: string[];
}

interface ParsedConfig {
  generated_at: string;
  status?: string;
  resumed?: boolean;
  completed_steps?: number;
  total_steps?: number;
  duration_sec?: number;
  dry_run: boolean;
  optimization_goal: string;
  regime?: string;
  model: {
    path: string;
    name: string;
    architecture: string;
    quantization: string;
    is_moe?: boolean;
    expert_count?: number;
    layers: number;
    file_size_mb: number;
    auxiliaries?: {
      has_embedded_mtp?: boolean;
      nextn_predict_layers?: number;
      discovered_mmproj?: string;
      discovered_draft?: string;
      discovered_lora?: string;
    };
  };
  hardware: {
    os: string;
    arch: string;
    cpu_model: string;
    physical_cores: number;
    logical_threads: number;
    ram_total_gb: number;
    vram_total_mb?: number;
    primary_backend: string;
  };
  optimal_config: {
    probe_id: string;
    threads: number;
    threads_batch: number;
    n_gpu_layers: number;
    fit?: boolean;
    fit_target_mb?: number;
    n_cpu_moe?: number;
    override_tensor?: string;
    ctx_size: number;
    batch_size: number;
    ubatch_size: number;
    flash_attn: boolean;
    cache_type_k: string;
    cache_type_v: string;
    kv_offload?: boolean;
    kv_unified?: string;
    load_mode?: string;
    repack?: string;
    cache_ram_mib?: number;
    mmproj_path?: string;
    mmproj_offload?: boolean;
    draft_model_path?: string;
    spec_type?: string;
    spec_draft_n_max?: number;
    spec_draft_p_min?: number;
    lora_path?: string;
    mlock: boolean;
    jinja?: boolean;
    reasoning?: string;
    reasoning_format?: string;
    reasoning_effort?: string;
    reasoning_budget?: number;
    temp?: number;
    top_p?: number;
    top_k?: number;
    min_p?: number;
    repeat_penalty?: number;
    cli_args: string[];
  };
  benchmark_metrics: {
    suite?: string;
    tests_passed: number;
    tests_total: number;
    earned_points?: number;
    max_points?: number;
    quality_score: number;
    avg_eval_tok_s: number;
    avg_prompt_tok_s: number;
    avg_ttft_ms: number;
    peak_memory_mb: number;
    efficiency_score: number;
  };
  probes: ProbeEntry[];
}

interface RunResult {
  exitCode: number;
  timedOut?: boolean;
  dryRun?: boolean;
  command: string;
  rawOutput: string;
  reportFolderName: string;
  reportPath?: string;
  files: Record<string, string>;
}

interface SavedReportSummary {
  folder: string;
  path: string;
  status: string;
  dryRun: boolean;
  model: string;
  goal: string;
  completedSteps: number;
  totalSteps: number;
  elapsedSec: number;
  updatedAt: string;
  hasLog: boolean;
  hasReport: boolean;
  resumable: boolean;
}

interface ScannedModel {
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

interface ModelsScanResponse {
  dir: string;
  exists: boolean;
  models: ScannedModel[];
  all_files?: ScannedFileEntry[];
  aux_files: {
    mmproj: string[];
    draft: string[];
    lora: string[];
  };
  from_cache?: boolean;
  cached_at?: string;
  error?: string;
}

interface ConfigResponse {
  paths: {
    models_dir: string;
    models_cache_file?: string;
    reports_dir: string;
    llama_server_bin: string;
  };
  cached_models_dir?: string;
  defaults: {
    ctx_size?: number;
    max_probes?: number;
    goal?: 'balanced' | 'throughput' | 'latency' | 'quality';
    format?: 'both' | 'json' | 'yaml';
    verbosity?: number;
  };
  ui: {
    default_verbosity?: number;
    context_options?: number[];
    model_presets?: string[];
  };
}

const THEME_STORAGE_KEY = 'llama-opt-theme';
const MODELS_DIR_STORAGE_KEY = 'llama-opt-models-dir';
const CUSTOM_MODEL_SENTINEL = '__custom__';

function getInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // Ignore storage access errors
  }
  return 'dark';
}

function getSavedModelsDir(): string {
  try {
    return localStorage.getItem(MODELS_DIR_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

function basenameOf(filePath: string): string {
  if (!filePath) return '';
  const parts = filePath.split('/');
  return parts[parts.length - 1] || filePath;
}

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [section, setSection] = useState<ActiveSection>('workbench');

  const [modelsDir, setModelsDir] = useState<string>(getSavedModelsDir);
  const [modelPresets, setModelPresets] = useState<string[]>([]);
  const [contextOptions, setContextOptions] = useState<number[]>([4096, 8192, 16384]);
  const [reportsDir, setReportsDir] = useState<string>('./reports');

  const [scannedModels, setScannedModels] = useState<ScannedModel[]>([]);
  const [allFiles, setAllFiles] = useState<ScannedFileEntry[]>([]);
  const [catalogFilter, setCatalogFilter] = useState<'all' | 'models' | 'aux'>('all');
  const [catalogSearch, setCatalogSearch] = useState<string>('');
  const [savingOverrideKey, setSavingOverrideKey] = useState<string | null>(null);
  const [auxCatalog, setAuxCatalog] = useState<ModelsScanResponse['aux_files']>({
    mmproj: [],
    draft: [],
    lora: [],
  });
  const [scanStatus, setScanStatus] = useState<{
    checked: boolean;
    exists: boolean;
    loading: boolean;
    fromCache?: boolean;
    cachedAt?: string;
    error?: string;
  }>({
    checked: false,
    exists: false,
    loading: false,
  });

  const [selectedModelKey, setSelectedModelKey] = useState<string>('');
  const [customModelPath, setCustomModelPath] = useState<string>('');

  const [ctxSize, setCtxSize] = useState<number>(8192);
  const [maxProbes, setMaxProbes] = useState<number>(8);
  const [goal, setGoal] = useState<'balanced' | 'throughput' | 'latency' | 'quality'>('balanced');
  const [format, setFormat] = useState<'both' | 'json' | 'yaml'>('both');
  const [verbosity, setVerbosity] = useState<number>(2);
  const [threadsOverride, setThreadsOverride] = useState<string>('');

  // Auxiliary model toggles & overrides
  const [useMmproj, setUseMmproj] = useState<boolean>(true);
  const [mmprojOverride, setMmprojOverride] = useState<string>('');
  const [useMtp, setUseMtp] = useState<boolean>(true);
  const [useDraft, setUseDraft] = useState<boolean>(true);
  const [draftOverride, setDraftOverride] = useState<string>('');
  const [useLora, setUseLora] = useState<boolean>(true);
  const [loraOverride, setLoraOverride] = useState<string>('');

  const [runMode, setRunMode] = useState<'dry-run' | 'live'>('dry-run');
  const [llamaServerBin, setLlamaServerBin] = useState<string>('llama-server');
  const [llamaServerFound, setLlamaServerFound] = useState<boolean>(false);

  const [isRunning, setIsRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [runResult, setRunResult] = useState<RunResult | null>(null);
  const [artifactTab, setArtifactTab] = useState<ArtifactTab>('REPORT.md');
  const [markdownViewMode, setMarkdownViewMode] = useState<'preview' | 'raw'>('preview');
  const [selectedCmdProbeId, setSelectedCmdProbeId] = useState<string>('');
  const [expandedProbeIds, setExpandedProbeIds] = useState<Record<string, boolean>>({});
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [sourceFiles, setSourceFiles] = useState<string[]>([]);
  const [selectedSource, setSelectedSource] = useState<string>('src/main.cpp');
  const [sourceContent, setSourceContent] = useState<string>('');
  const [binaryReady, setBinaryReady] = useState<boolean>(true);
  const [sortBy, setSortBy] = useState<'efficiency_score' | 'avg_eval_tok_s' | 'avg_ttft_ms'>('efficiency_score');
  const [savedReports, setSavedReports] = useState<SavedReportSummary[]>([]);
  const [loadingSavedReport, setLoadingSavedReport] = useState<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle('dark', theme === 'dark');
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage write errors
    }
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem(MODELS_DIR_STORAGE_KEY, modelsDir);
    } catch {
      // Ignore storage write errors
    }
  }, [modelsDir]);

  const effectiveModelArg = useMemo(() => {
    if (selectedModelKey === CUSTOM_MODEL_SENTINEL) {
      return customModelPath.trim();
    }
    return selectedModelKey;
  }, [selectedModelKey, customModelPath]);

  const selectedScannedMeta = useMemo(() => {
    if (!effectiveModelArg) return undefined;
    return scannedModels.find((m) => m.path === effectiveModelArg || m.filename === effectiveModelArg);
  }, [scannedModels, effectiveModelArg]);

  const resolvedModelPreview = useMemo(() => {
    const m = effectiveModelArg.trim();
    const dir = modelsDir.trim().replace(/\/+$/, '');
    if (!m) return '';
    if (m.startsWith('/') || !dir) return m;
    return `${dir}/${m}`;
  }, [effectiveModelArg, modelsDir]);

  const scanModelsDir = useCallback(
    async (dirToScan: string, forceRescan = false): Promise<ModelsScanResponse | null> => {
      const clean = dirToScan.trim();
      if (!clean) {
        setScannedModels([]);
        setAuxCatalog({mmproj: [], draft: [], lora: []});
        setScanStatus({checked: false, exists: false, loading: false});
        return null;
      }
      setScanStatus({checked: true, exists: false, loading: true});
      try {
        const url = `/api/models?dir=${encodeURIComponent(clean)}${forceRescan ? '&rescan=true' : ''}`;
        const resp = await fetch(url);
        const data = (await resp.json()) as ModelsScanResponse;
        const modelsList = Array.isArray(data.models) ? data.models : [];
        setScannedModels(modelsList);
        setAllFiles(Array.isArray(data.all_files) ? data.all_files : []);
        setAuxCatalog(data.aux_files || {mmproj: [], draft: [], lora: []});
        setScanStatus({
          checked: true,
          exists: Boolean(data.exists),
          loading: false,
          fromCache: Boolean(data.from_cache),
          cachedAt: data.cached_at,
          error: data.error,
        });
        if (modelsList.length > 0) {
          setSelectedModelKey((prev) => {
            if (prev && modelsList.some((m) => m.path === prev || m.filename === prev)) {
              return prev;
            }
            return modelsList[0].path;
          });
          setMmprojOverride('');
          setDraftOverride('');
          setLoraOverride('');
        }
        return data;
      } catch (err) {
        setScannedModels([]);
        setAllFiles([]);
        setScanStatus({
          checked: true,
          exists: false,
          loading: false,
          error: err instanceof Error ? err.message : 'Scan failed',
        });
        return null;
      }
    },
    [],
  );

  const updateCatalogOverride = useCallback(
    async (fileKey: string, role: string, parentModel: string) => {
      setSavingOverrideKey(fileKey);
      setRunError(null);
      try {
        const resp = await fetch('/api/models/overrides', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            key: fileKey,
            role,
            parent_model: parentModel,
            dir: modelsDir.trim(),
          }),
        });
        const data = (await resp.json()) as ModelsScanResponse & {error?: string};
        if (!resp.ok) {
          setRunError(data.error || 'Failed to save catalog override');
          return;
        }
        const modelsList = Array.isArray(data.models) ? data.models : [];
        setScannedModels(modelsList);
        setAllFiles(Array.isArray(data.all_files) ? data.all_files : []);
        setAuxCatalog(data.aux_files || {mmproj: [], draft: [], lora: []});
        setScanStatus((prev) => ({
          ...prev,
          exists: Boolean(data.exists),
          fromCache: false,
          cachedAt: data.cached_at,
        }));
        setSelectedModelKey((prev) => {
          if (prev && modelsList.some((m) => m.path === prev || m.filename === prev)) {
            return prev;
          }
          return modelsList[0]?.path || modelPresets[0] || '';
        });
      } catch (err) {
        setRunError(err instanceof Error ? err.message : 'Network error saving catalog override');
      } finally {
        setSavingOverrideKey(null);
      }
    },
    [modelsDir, modelPresets],
  );

  const refreshSavedReports = useCallback(async (): Promise<SavedReportSummary[]> => {
    try {
      const resp = await fetch('/api/reports');
      if (!resp.ok) return [];
      const data = (await resp.json()) as {reports?: SavedReportSummary[]};
      const list = Array.isArray(data.reports) ? data.reports : [];
      setSavedReports(list);
      return list;
    } catch {
      return [];
    }
  }, []);

  const loadSavedReport = useCallback(
    async (folder: string, targetSection?: ActiveSection, targetTab?: ArtifactTab) => {
      setLoadingSavedReport(folder);
      try {
        const resp = await fetch(`/api/reports/${encodeURIComponent(folder)}`);
        if (!resp.ok) return;
        const data = (await resp.json()) as {
          reportFolderName: string;
          reportPath: string;
          files: Record<string, string>;
        };
        const files = data.files || {};
        setRunError(null);
        setRunResult({
          exitCode: 0,
          dryRun: files['llama-server-config.json']
            ? Boolean((JSON.parse(files['llama-server-config.json']) as {dry_run?: boolean}).dry_run)
            : false,
          command: `llama-opt --resume ${data.reportPath}`,
          rawOutput: files['llama-opt.log'] || '',
          reportFolderName: data.reportFolderName,
          reportPath: data.reportPath,
          files,
        });
        if (targetTab && files[targetTab]) {
          setArtifactTab(targetTab);
        } else if (files['REPORT.md']) {
          setArtifactTab('REPORT.md');
        } else if (files['llama-opt.log']) {
          setArtifactTab('llama-opt.log');
        }
        if (targetSection) {
          setSection(targetSection);
        }
      } catch {
        // Ignore load failure
      } finally {
        setLoadingSavedReport(null);
      }
    },
    [],
  );

  const stopRun = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
  }, []);

  const executeCli = useCallback(
    async (
      dryOverride?: boolean,
      overrides?: {
        model?: string;
        modelsDir?: string;
        llamaServerBin?: string;
        ctxSize?: number;
        maxProbes?: number;
        goal?: 'balanced' | 'throughput' | 'latency' | 'quality';
        format?: 'both' | 'json' | 'yaml';
        verbosity?: number;
        resumeFolder?: string;
      },
    ) => {
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      const useDryRun = typeof dryOverride === 'boolean' ? dryOverride : runMode === 'dry-run';
      const targetModel = overrides?.model ?? effectiveModelArg;
      let wasAborted = false;
      setIsRunning(true);
      setRunError(null);
      setRunResult({
        exitCode: -1,
        dryRun: useDryRun,
        command: '',
        rawOutput: '',
        reportFolderName: overrides?.resumeFolder || '',
        files: {},
      });

      try {
        const resp = await fetch('/api/cli/run-stream', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          signal: controller.signal,
          body: JSON.stringify({
            model: targetModel,
            modelsDir: overrides?.modelsDir ?? modelsDir.trim(),
            llamaServerBin: overrides?.llamaServerBin ?? llamaServerBin.trim(),
            ctxSize: overrides?.ctxSize ?? ctxSize,
            maxProbes: overrides?.maxProbes ?? maxProbes,
            goal: overrides?.goal ?? goal,
            format: overrides?.format ?? format,
            verbosity: overrides?.verbosity ?? verbosity,
            threads: threadsOverride ? Number(threadsOverride) : 0,
            useMmproj,
            mmprojPath: mmprojOverride.trim(),
            useMtp,
            useDraft,
            draftPath: draftOverride.trim(),
            useLora,
            loraPath: loraOverride.trim(),
            dryRun: useDryRun,
            resumeFolder: overrides?.resumeFolder || '',
          }),
        });

        if (!resp.ok) {
          const errData = (await resp.json().catch(() => ({}))) as {error?: string};
          setRunError(errData.error || 'Failed to execute llama-opt binary');
          return;
        }

        if (!resp.body) {
          setRunError('Streaming response body unavailable');
          return;
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        const handleStreamEvent = (line: string) => {
          const trimmed = line.trim();
          if (!trimmed) return;
          let evt: {
            type?: string;
            command?: string;
            dryRun?: boolean;
            text?: string;
            exitCode?: number;
            timedOut?: boolean;
            reportFolderName?: string;
            reportPath?: string;
            files?: Record<string, string>;
          };
          try {
            evt = JSON.parse(trimmed);
          } catch {
            return;
          }

          if (evt.type === 'start') {
            setRunResult((prev) => ({
              exitCode: prev?.exitCode ?? -1,
              dryRun: evt.dryRun ?? useDryRun,
              command: evt.command || prev?.command || '',
              rawOutput: prev?.rawOutput || '',
              reportFolderName: '',
              files: {},
            }));
          } else if (evt.type === 'chunk' && typeof evt.text === 'string') {
            const chunkText = evt.text;
            setRunResult((prev) => ({
              exitCode: prev?.exitCode ?? -1,
              dryRun: prev?.dryRun ?? useDryRun,
              command: prev?.command || '',
              rawOutput: (prev?.rawOutput || '') + chunkText,
              reportFolderName: prev?.reportFolderName || '',
              reportPath: prev?.reportPath,
              files: prev?.files || {},
            }));
          } else if (evt.type === 'done') {
            const files = evt.files || {};
            const exitCode = evt.exitCode ?? 1;
            const timedOut = Boolean(evt.timedOut);
            setRunResult((prev) => ({
              exitCode,
              timedOut,
              dryRun: evt.dryRun ?? useDryRun,
              command: evt.command || prev?.command || '',
              rawOutput: prev?.rawOutput || '',
              reportFolderName: evt.reportFolderName || '',
              reportPath: evt.reportPath,
              files,
            }));
            if (timedOut) {
              setRunError(
                'Live benchmark timed out before completing all probes. Review the CLI output below or reduce Max Probes.',
              );
            } else if (exitCode !== 0) {
              setRunError(
                `llama-opt exited with status ${exitCode}. Check the CLI execution output below for details.`,
              );
            }
            if (files['REPORT.md']) {
              setArtifactTab('REPORT.md');
            } else if (files['llama-server-config.json']) {
              setArtifactTab('llama-server-config.json');
            } else if (files['llama-server-config.yaml']) {
              setArtifactTab('llama-server-config.yaml');
            } else if (files['llama-opt.log']) {
              setArtifactTab('llama-opt.log');
            }
          }
        };

        while (true) {
          const {done, value} = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, {stream: true});
          let nlIdx = buffer.indexOf('\n');
          while (nlIdx !== -1) {
            const line = buffer.slice(0, nlIdx);
            buffer = buffer.slice(nlIdx + 1);
            handleStreamEvent(line);
            nlIdx = buffer.indexOf('\n');
          }
        }
        buffer += decoder.decode();
        if (buffer.trim()) {
          handleStreamEvent(buffer);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          wasAborted = true;
          setRunError('Benchmark run stopped. Partial completed probes (if any) were saved for resume.');
          setRunResult((prev) => (prev ? {...prev, exitCode: 130} : prev));
        } else {
          setRunError(err instanceof Error ? err.message : 'Network error running CLI');
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsRunning(false);
        if (wasAborted) {
          await new Promise((r) => setTimeout(r, 600));
          const latestList = await refreshSavedReports();
          if (latestList.length > 0 && (overrides?.resumeFolder || !latestList[0].dryRun)) {
            const targetFolder = overrides?.resumeFolder || latestList[0].folder;
            try {
              const rResp = await fetch(`/api/reports/${encodeURIComponent(targetFolder)}`);
              if (rResp.ok) {
                const bundle = (await rResp.json()) as {
                  reportFolderName: string;
                  reportPath: string;
                  files: Record<string, string>;
                };
                if (Object.keys(bundle.files || {}).length > 0) {
                  setRunResult((prev) => ({
                    exitCode: prev?.exitCode ?? 130,
                    dryRun: prev?.dryRun,
                    command: prev?.command || '',
                    rawOutput: prev?.rawOutput || bundle.files['llama-opt.log'] || '',
                    reportFolderName: bundle.reportFolderName,
                    reportPath: bundle.reportPath,
                    files: bundle.files,
                  }));
                }
              }
            } catch {
              // Ignore partial fetch error
            }
          }
        } else {
          refreshSavedReports();
        }
      }
    },
    [
      runMode,
      effectiveModelArg,
      modelsDir,
      llamaServerBin,
      ctxSize,
      maxProbes,
      goal,
      format,
      verbosity,
      threadsOverride,
      useMmproj,
      mmprojOverride,
      useMtp,
      useDraft,
      draftOverride,
      useLora,
      loraOverride,
      refreshSavedReports,
    ],
  );

  // Initial load: fetch config & CLI info, optionally scan configured models directory, then run initial dry-run
  useEffect(() => {
    let cancelled = false;
    (async () => {
      let loadedCfg: ConfigResponse | null = null;
      try {
        const [cfgRes, infoRes] = await Promise.all([
          fetch('/api/config'),
          fetch('/api/cli/info'),
        ]);
        refreshSavedReports();
        if (cfgRes.ok) {
          loadedCfg = (await cfgRes.json()) as ConfigResponse;
        }
        if (infoRes.ok) {
          const info = await infoRes.json();
          if (!cancelled) {
            setBinaryReady(Boolean(info.binaryExists));
            setLlamaServerFound(Boolean(info.llamaServerFound));
            if (Array.isArray(info.sourceFiles)) setSourceFiles(info.sourceFiles);
          }
        }
      } catch {
        // Ignore startup fetch errors
      }
      if (cancelled) return;

      const presets = loadedCfg?.ui?.model_presets || [];
      const ctxOpts = loadedCfg?.ui?.context_options || [4096, 8192, 16384];
      const initDir = getSavedModelsDir() || loadedCfg?.paths?.models_dir || loadedCfg?.cached_models_dir || '';
      const initBin = loadedCfg?.paths?.llama_server_bin || 'llama-server';
      const initCtx = loadedCfg?.defaults?.ctx_size || 8192;
      const initProbes = loadedCfg?.defaults?.max_probes || 8;
      const initGoal = (loadedCfg?.defaults?.goal as typeof goal) || 'balanced';
      const initFormat = (loadedCfg?.defaults?.format as typeof format) || 'both';
      const initVerb = loadedCfg?.ui?.default_verbosity ?? loadedCfg?.defaults?.verbosity ?? 2;

      setModelPresets(presets);
      setContextOptions(ctxOpts);
      if (loadedCfg?.paths?.reports_dir) setReportsDir(loadedCfg.paths.reports_dir);
      if (initDir) setModelsDir(initDir);
      setLlamaServerBin(initBin);
      setCtxSize(initCtx);
      setMaxProbes(initProbes);
      setGoal(initGoal);
      setFormat(initFormat);
      setVerbosity(initVerb);

      let initialModel = presets[0] || '';
      if (initDir) {
        const scan = await scanModelsDir(initDir, false);
        if (!cancelled && scan?.models?.length) {
          initialModel = scan.models[0].path;
        }
      }
      if (!cancelled) {
        if (initialModel) setSelectedModelKey(initialModel);
        await executeCli(true, {
          model: initialModel,
          modelsDir: initDir,
          llamaServerBin: initBin,
          ctxSize: initCtx,
          maxProbes: initProbes,
          goal: initGoal,
          format: initFormat,
          verbosity: initVerb,
        });
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Re-check llama-server availability when binary path changes
  useEffect(() => {
    const trimmed = llamaServerBin.trim();
    if (!trimmed) return;
    const t = setTimeout(() => {
      fetch(`/api/cli/info?llamaServerBin=${encodeURIComponent(trimmed)}`)
        .then((r) => r.json())
        .then((info) => setLlamaServerFound(Boolean(info.llamaServerFound)))
        .catch(() => {});
    }, 300);
    return () => clearTimeout(t);
  }, [llamaServerBin]);

  useEffect(() => {
    if (!selectedSource) return;
    fetch(`/api/cli/file?path=${encodeURIComponent(selectedSource)}`)
      .then((r) => r.json())
      .then((data) => {
        if (typeof data.content === 'string') {
          setSourceContent(data.content);
        }
      })
      .catch(() => {});
  }, [selectedSource]);

  const parsedConfig: ParsedConfig | null = useMemo(() => {
    const raw = runResult?.files?.['llama-server-config.json'];
    if (!raw) return null;
    try {
      return JSON.parse(raw) as ParsedConfig;
    } catch {
      return null;
    }
  }, [runResult]);

  const sortedProbes = useMemo(() => {
    if (!parsedConfig?.probes) return [];
    return [...parsedConfig.probes].sort((a, b) => {
      if (sortBy === 'avg_ttft_ms') return a.avg_ttft_ms - b.avg_ttft_ms;
      return b[sortBy] - a[sortBy];
    });
  }, [parsedConfig, sortBy]);

  useEffect(() => {
    setSelectedCmdProbeId('');
    setExpandedProbeIds({});
  }, [parsedConfig?.generated_at, runResult?.reportPath]);

  const getProbeCommand = useCallback(
    (probe?: ProbeEntry | null) => {
      const bin = llamaServerBin || 'llama-server';
      if (!probe) {
        return parsedConfig ? `${bin} ${parsedConfig.optimal_config.cli_args.join(' ')}` : '';
      }
      if (Array.isArray(probe.cli_args) && probe.cli_args.length > 0) {
        return `${bin} ${probe.cli_args.join(' ')}`;
      }
      // Graceful fallback for older saved reports generated before per-probe cli_args existed
      const args: string[] = [
        '-m',
        parsedConfig?.model.path || '',
        '-c',
        String(parsedConfig?.optimal_config.ctx_size ?? ctxSize),
        '-ngl',
        String(probe.n_gpu_layers),
        '-t',
        String(probe.threads),
        '-tb',
        String(probe.threads_batch),
        '-b',
        String(probe.batch_size),
        '-ub',
        String(probe.ubatch_size),
        '-fa',
        probe.flash_attn ? 'on' : 'off',
        '-ctk',
        probe.cache_type_k,
      ];
      if (probe.fit) {
        args.push('-fit', 'on', '-fitt', String(probe.fit_target_mb ?? 1024));
      }
      if (probe.n_cpu_moe !== undefined && probe.n_cpu_moe >= 0) {
        args.push('-ncmoe', String(probe.n_cpu_moe));
      }
      if (probe.override_tensor) args.push('-ot', probe.override_tensor);
      if (probe.kv_offload === false) args.push('-nkvo');
      if (probe.kv_unified === 'off') args.push('-no-kvu');
      if (probe.load_mode && probe.load_mode !== 'auto') args.push('-lm', probe.load_mode);
      if (probe.repack === 'off') args.push('-nr');
      if (probe.spec_type) args.push('--spec-type', probe.spec_type);
      if (probe.draft_model_path) args.push('-md', probe.draft_model_path);
      if (probe.mmproj_path) args.push('--mmproj', probe.mmproj_path);
      if (probe.lora_path) args.push('--lora', probe.lora_path);
      if (probe.reasoning) args.push('--reasoning', probe.reasoning);
      if (probe.reasoning_format) args.push('--reasoning-format', probe.reasoning_format);
      if (probe.reasoning_effort) args.push('--reasoning-effort', probe.reasoning_effort);
      if (probe.reasoning_budget !== undefined && probe.reasoning_budget >= 0) {
        args.push('--reasoning-budget', String(probe.reasoning_budget));
      }
      if (probe.temp !== undefined) args.push('--temp', probe.temp.toFixed(2));
      if (probe.top_k !== undefined) args.push('--top-k', String(probe.top_k));
      if (probe.min_p !== undefined) args.push('--min-p', probe.min_p.toFixed(2));
      if (probe.repeat_penalty !== undefined) args.push('--repeat-penalty', probe.repeat_penalty.toFixed(2));
      return `${bin} ${args.filter(Boolean).join(' ')}`;
    },
    [llamaServerBin, parsedConfig, ctxSize],
  );

  const inspectedProbe = useMemo(() => {
    if (!parsedConfig || !selectedCmdProbeId) return null;
    return parsedConfig.probes.find((p) => p.id === selectedCmdProbeId) || null;
  }, [parsedConfig, selectedCmdProbeId]);

  const activeWorkbenchCommand = useMemo(
    () => getProbeCommand(inspectedProbe),
    [getProbeCommand, inspectedProbe],
  );

  const copyText = (key: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  };

  const filteredCatalogFiles = useMemo(() => {
    const q = catalogSearch.trim().toLowerCase();
    return allFiles.filter((f) => {
      if (catalogFilter === 'models' && f.effective_role !== 'model') return false;
      if (catalogFilter === 'aux' && f.effective_role === 'model') return false;
      if (!q) return true;
      return (
        f.filename.toLowerCase().includes(q) ||
        f.architecture.toLowerCase().includes(q) ||
        f.effective_role.toLowerCase().includes(q) ||
        f.resolved_parent.toLowerCase().includes(q)
      );
    });
  }, [allFiles, catalogFilter, catalogSearch]);

  const navItems: {id: ActiveSection; label: string}[] = [
    {id: 'workbench', label: 'Workbench'},
    {id: 'catalog', label: allFiles.length > 0 ? `Models & Aux (${allFiles.length})` : 'Models & Aux'},
    {id: 'matrix', label: 'Probe Matrix'},
    {id: 'artifacts', label: 'Artifacts'},
    {id: 'source', label: 'C++20 Source'},
  ];

  const effectiveMmprojDisplay =
    mmprojOverride.trim() || selectedScannedMeta?.discovered_mmproj || parsedConfig?.model?.auxiliaries?.discovered_mmproj || '';
  const effectiveDraftDisplay =
    draftOverride.trim() || selectedScannedMeta?.discovered_draft || parsedConfig?.model?.auxiliaries?.discovered_draft || '';
  const effectiveLoraDisplay =
    loraOverride.trim() ||
    selectedScannedMeta?.discovered_loras?.[0] ||
    parsedConfig?.model?.auxiliaries?.discovered_lora ||
    '';
  const detectedMtpLayers =
    selectedScannedMeta?.has_embedded_mtp
      ? selectedScannedMeta.nextn_predict_layers
      : parsedConfig?.model?.auxiliaries?.has_embedded_mtp
        ? parsedConfig.model.auxiliaries.nextn_predict_layers ?? 1
        : 0;

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 transition-colors">
      {/* Three-Zone Top Bar Contract */}
      <header className="sticky top-0 z-20 bg-white dark:bg-slate-900 border-b border-slate-200 dark:border-slate-800">
        <div className="max-w-[1200px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#workbench"
            onClick={(e) => {
              e.preventDefault();
              setSection('workbench');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap shrink-0"
          >
            llama-opt
          </a>

          <nav className="flex items-center gap-6 overflow-x-auto">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setSection(item.id)}
                className={`text-sm font-medium transition-colors whitespace-nowrap shrink-0 py-1 border-b-2 ${
                  section === item.id
                    ? 'text-slate-900 dark:text-slate-100 border-blue-600 dark:border-blue-500'
                    : 'text-slate-600 dark:text-slate-400 border-transparent hover:text-slate-900 dark:hover:text-slate-100'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="shrink-0 flex items-center gap-2">
            {isRunning && (
              <button
                type="button"
                onClick={stopRun}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium text-rose-700 dark:text-rose-300 bg-rose-50 dark:bg-rose-950/60 hover:bg-rose-100 dark:hover:bg-rose-900/60 border border-rose-200 dark:border-rose-800 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                <Square className="w-3.5 h-3.5" />
                <span>Stop</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => executeCli()}
              disabled={isRunning}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              {isRunning
                ? 'Running Probes...'
                : runMode === 'live'
                  ? 'Run Live'
                  : 'Run Dry-Run'}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1200px] mx-auto px-6 py-8 space-y-8">
        {/* Intro Strip + Workspace Theme Switcher */}
        <section className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-slate-200 dark:border-slate-800">
          <div className="space-y-1.5">
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-100">
              llama-server Auto-Tuning Console
            </h1>
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
              <span>C++20 Native Binary</span>
              <span aria-hidden="true">·</span>
              <span>GGUF v2/v3 + Auxiliary Scanner</span>
              <span aria-hidden="true">·</span>
              <span>Node.js q-bench ESM Verifier</span>
              <span aria-hidden="true">·</span>
              <span>{binaryReady ? 'Compiled CLI Ready' : 'CLI Build Required'}</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-6">
            {parsedConfig && (
              <div className="flex flex-wrap items-center gap-6 text-xs text-slate-600 dark:text-slate-400 tabular-nums">
                <div>
                  <span className="text-slate-400 dark:text-slate-500 block">Run Type</span>
                  <span
                    className={`font-mono font-semibold ${
                      parsedConfig.dry_run
                        ? 'text-amber-600 dark:text-amber-400'
                        : 'text-emerald-700 dark:text-emerald-400'
                    }`}
                  >
                    {parsedConfig.dry_run ? 'Dry-Run (Simulated)' : 'Live Benchmark'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400 dark:text-slate-500 block">Winner</span>
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {parsedConfig.optimal_config.probe_id}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400 dark:text-slate-500 block">q-bench Score</span>
                  <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                    {parsedConfig.benchmark_metrics.earned_points !== undefined
                      ? `${parsedConfig.benchmark_metrics.earned_points.toFixed(0)}/${(parsedConfig.benchmark_metrics.max_points ?? 135).toFixed(0)} pts`
                      : `${parsedConfig.benchmark_metrics.tests_passed}/${parsedConfig.benchmark_metrics.tests_total} Passed`}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400 dark:text-slate-500 block">Decode Speed</span>
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {parsedConfig.benchmark_metrics.avg_eval_tok_s.toFixed(1)} tok/s
                  </span>
                </div>
                <div>
                  <span className="text-slate-400 dark:text-slate-500 block">TTFT</span>
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {parsedConfig.benchmark_metrics.avg_ttft_ms.toFixed(0)} ms
                  </span>
                </div>
              </div>
            )}

            {/* Theme Segmented Control */}
            <div
              role="group"
              aria-label="Color theme"
              className="inline-flex items-center gap-1 p-1 bg-slate-200/70 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg shrink-0"
            >
              <button
                type="button"
                onClick={() => setTheme('dark')}
                aria-pressed={theme === 'dark'}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  theme === 'dark'
                    ? 'bg-slate-800 text-slate-100 shadow-sm'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <Moon className="w-3.5 h-3.5" />
                <span>Dark</span>
              </button>
              <button
                type="button"
                onClick={() => setTheme('light')}
                aria-pressed={theme === 'light'}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  theme === 'light'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <Sun className="w-3.5 h-3.5" />
                <span>Light</span>
              </button>
            </div>
          </div>
        </section>

        {runError && (
          <div className="p-4 bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-900 rounded-lg text-sm text-rose-800 dark:text-rose-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <span>{runError}</span>
            <div className="flex items-center gap-2 shrink-0">
              {runResult?.files?.['llama-opt.log'] && (
                <button
                  type="button"
                  onClick={() => {
                    setArtifactTab('llama-opt.log');
                    setSection('artifacts');
                  }}
                  className="px-3 py-1.5 text-xs font-medium bg-white/80 dark:bg-slate-900 text-rose-800 dark:text-rose-200 border border-rose-300 dark:border-rose-800 rounded-md hover:bg-white dark:hover:bg-slate-800 whitespace-nowrap"
                >
                  Inspect llama-opt.log
                </button>
              )}
              {runResult?.reportFolderName &&
                runResult?.files?.['llama-opt.checkpoint.json'] &&
                parsedConfig?.status !== 'completed' &&
                !isRunning && (
                  <button
                    type="button"
                    onClick={() =>
                      executeCli(Boolean(runResult.dryRun), {
                        resumeFolder: runResult.reportFolderName,
                      })
                    }
                    className="px-3 py-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-md whitespace-nowrap"
                  >
                    Resume Partial Run ({parsedConfig?.completed_steps ?? parsedConfig?.probes?.length ?? 0}/
                    {parsedConfig?.total_steps ?? '?'})
                  </button>
                )}
            </div>
          </div>
        )}

        {section === 'workbench' && (
          <div className="space-y-8">
            {/* Parameter Controls & Discovered Hardware */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
              <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 flex flex-col justify-between space-y-5">
                <div className="space-y-4">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                      <SlidersHorizontal className="w-4 h-4 text-slate-500 dark:text-slate-400" />
                      <span>CLI Invocation Options</span>
                    </div>
                    <div
                      role="group"
                      aria-label="Execution mode"
                      className="inline-flex items-center gap-1 p-0.5 bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-md shrink-0"
                    >
                      <button
                        type="button"
                        onClick={() => setRunMode('dry-run')}
                        aria-pressed={runMode === 'dry-run'}
                        className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                          runMode === 'dry-run'
                            ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
                            : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                        }`}
                      >
                        Dry-Run
                      </button>
                      <button
                        type="button"
                        onClick={() => setRunMode('live')}
                        aria-pressed={runMode === 'live'}
                        className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                          runMode === 'live'
                            ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100 shadow-sm'
                            : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                        }`}
                      >
                        Live
                      </button>
                    </div>
                  </div>

                  {/* Host Binary + Models Directory Paths */}
                  <div className="grid grid-cols-1 gap-3">
                    <div className="space-y-1">
                      <label htmlFor="models-dir-input" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Models Directory (--models-dir)
                      </label>
                      <div className="flex gap-1.5">
                        <input
                          id="models-dir-input"
                          type="text"
                          value={modelsDir}
                          onChange={(e) => setModelsDir(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' && modelsDir.trim() && !scanStatus.loading) {
                              e.preventDefault();
                              scanModelsDir(modelsDir, false);
                            }
                          }}
                          placeholder="/path/to/gguf/models"
                          className="flex-1 min-w-0 px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                        />
                        <button
                          type="button"
                          onClick={() => scanModelsDir(modelsDir, false)}
                          disabled={!modelsDir.trim() || scanStatus.loading}
                          title="Load cached models for this directory or scan if not cached yet"
                          className="inline-flex items-center gap-1.5 px-2.5 py-2 text-xs font-medium bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-100 border border-slate-200 dark:border-slate-700 rounded-md disabled:opacity-50 whitespace-nowrap shrink-0"
                        >
                          <FolderSearch className="w-3.5 h-3.5" />
                          <span>{scanStatus.loading ? 'Scanning...' : 'Scan'}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => scanModelsDir(modelsDir, true)}
                          disabled={!modelsDir.trim() || scanStatus.loading}
                          title="Read physical GGUF files from disk and refresh the models cache"
                          className="inline-flex items-center gap-1.5 px-2.5 py-2 text-xs font-medium bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-100 border border-slate-200 dark:border-slate-700 rounded-md disabled:opacity-50 whitespace-nowrap shrink-0"
                        >
                          <RefreshCw className={`w-3.5 h-3.5 ${scanStatus.loading ? 'animate-spin' : ''}`} />
                          <span>Re-scan</span>
                        </button>
                      </div>
                      {scanStatus.checked && !scanStatus.loading && (
                        <p
                          className={`text-[11px] break-words ${
                            scanStatus.exists && scannedModels.length > 0
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-amber-700 dark:text-amber-400'
                          }`}
                        >
                          {scanStatus.exists
                            ? scanStatus.fromCache
                              ? `Loaded ${scannedModels.length} GGUF model(s) from cache${
                                  scanStatus.cachedAt ? ` (${new Date(scanStatus.cachedAt).toLocaleString()})` : ''
                                }.`
                              : `Scanned ${scannedModels.length} GGUF model(s) from disk and updated cache.`
                            : scanStatus.error || 'Directory not found on this host.'}
                        </p>
                      )}
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <label htmlFor="model-select" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          GGUF Model Selector (--model)
                        </label>
                        {allFiles.length > 0 && (
                          <button
                            type="button"
                            onClick={() => setSection('catalog')}
                            className="text-[11px] font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap"
                          >
                            Classify &amp; bind ({allFiles.length} files)
                          </button>
                        )}
                      </div>
                      <select
                        id="model-select"
                        value={selectedModelKey}
                        onChange={(e) => setSelectedModelKey(e.target.value)}
                        className="w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                      >
                        {scannedModels.length > 0 && (
                          <optgroup label="Discovered Local GGUF Models">
                            {scannedModels.map((m) => {
                              const tags = [
                                `${(m.size_mb / 1024).toFixed(1)} GB`,
                                m.architecture,
                                m.has_embedded_mtp ? 'MTP' : null,
                                m.discovered_mmproj ? 'mmproj' : null,
                                m.discovered_draft ? 'draft' : null,
                                m.discovered_loras.length > 0 ? 'LoRA' : null,
                              ]
                                .filter(Boolean)
                                .join(' · ');
                              return (
                                <option key={m.path} value={m.path}>
                                  {m.filename} ({tags})
                                </option>
                              );
                            })}
                          </optgroup>
                        )}
                        {modelPresets.length > 0 && (
                          <optgroup label="Configured Presets (llama-opt.config.json)">
                            {modelPresets.map((preset) => (
                              <option key={preset} value={preset}>
                                {preset}
                              </option>
                            ))}
                          </optgroup>
                        )}
                        <option value={CUSTOM_MODEL_SENTINEL}>Custom model path...</option>
                      </select>

                      {selectedModelKey === CUSTOM_MODEL_SENTINEL && (
                        <input
                          type="text"
                          value={customModelPath}
                          onChange={(e) => setCustomModelPath(e.target.value)}
                          placeholder="relative-model.gguf or /abs/path/to/model.gguf"
                          className="mt-1.5 w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                        />
                      )}

                      {resolvedModelPreview && (
                        <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400 truncate" title={resolvedModelPreview}>
                          Resolved: {resolvedModelPreview}
                        </p>
                      )}
                    </div>

                    <div className="space-y-1">
                      <label htmlFor="llama-server-input" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        llama-server Binary (--llama-server)
                      </label>
                      <input
                        id="llama-server-input"
                        type="text"
                        value={llamaServerBin}
                        onChange={(e) => setLlamaServerBin(e.target.value)}
                        placeholder="llama-server"
                        className="w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                      />
                      {runMode === 'live' && !llamaServerFound && (
                        <p className="text-[11px] text-amber-700 dark:text-amber-400">
                          Binary `{llamaServerBin || 'llama-server'}` not executable on this host. Set path or run locally.
                        </p>
                      )}
                    </div>
                  </div>

                  {/* Auxiliary Model Extensions Toggles */}
                  <div className="pt-2 border-t border-slate-100 dark:border-slate-800 space-y-2.5">
                    <span className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                      Auxiliary Discovery & Probe Flags
                    </span>
                    <div className="grid grid-cols-2 gap-x-3 gap-y-2 text-xs">
                      <label className="flex items-start gap-2 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={useMmproj}
                          onChange={(e) => setUseMmproj(e.target.checked)}
                          className="mt-0.5 rounded border-slate-300 dark:border-slate-700 text-blue-600 focus:ring-blue-600"
                        />
                        <span className="leading-tight">
                          <span className="font-medium text-slate-800 dark:text-slate-200 block">Vision (--mmproj)</span>
                          <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                            {useMmproj
                              ? effectiveMmprojDisplay
                                ? basenameOf(effectiveMmprojDisplay)
                                : 'auto-discover'
                              : 'disabled (--no-mmproj)'}
                          </span>
                        </span>
                      </label>

                      <label className="flex items-start gap-2 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={useMtp}
                          onChange={(e) => setUseMtp(e.target.checked)}
                          className="mt-0.5 rounded border-slate-300 dark:border-slate-700 text-blue-600 focus:ring-blue-600"
                        />
                        <span className="leading-tight">
                          <span className="font-medium text-slate-800 dark:text-slate-200 block">Embedded MTP</span>
                          <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                            {useMtp
                              ? detectedMtpLayers > 0
                                ? `NextN (${detectedMtpLayers}L)`
                                : 'auto-detect'
                              : 'disabled (--no-mtp)'}
                          </span>
                        </span>
                      </label>

                      <label className="flex items-start gap-2 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={useDraft}
                          onChange={(e) => setUseDraft(e.target.checked)}
                          className="mt-0.5 rounded border-slate-300 dark:border-slate-700 text-blue-600 focus:ring-blue-600"
                        />
                        <span className="leading-tight">
                          <span className="font-medium text-slate-800 dark:text-slate-200 block">Drafter (-md)</span>
                          <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                            {useDraft
                              ? effectiveDraftDisplay
                                ? basenameOf(effectiveDraftDisplay)
                                : 'auto-discover'
                              : 'disabled (--no-draft)'}
                          </span>
                        </span>
                      </label>

                      <label className="flex items-start gap-2 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={useLora}
                          onChange={(e) => setUseLora(e.target.checked)}
                          className="mt-0.5 rounded border-slate-300 dark:border-slate-700 text-blue-600 focus:ring-blue-600"
                        />
                        <span className="leading-tight">
                          <span className="font-medium text-slate-800 dark:text-slate-200 block">LoRA (--lora)</span>
                          <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                            {useLora
                              ? effectiveLoraDisplay
                                ? basenameOf(effectiveLoraDisplay)
                                : 'auto-discover'
                              : 'disabled (--no-lora)'}
                          </span>
                        </span>
                      </label>
                    </div>

                    {(useMmproj && auxCatalog.mmproj.length > 0) && (
                      <select
                        aria-label="Vision mmproj override"
                        value={mmprojOverride}
                        onChange={(e) => setMmprojOverride(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-[11px] font-mono bg-slate-50 dark:bg-slate-950 text-slate-800 dark:text-slate-200 border border-slate-200 dark:border-slate-800 rounded"
                      >
                        <option value="">mmproj: auto ({basenameOf(effectiveMmprojDisplay) || 'none'})</option>
                        {auxCatalog.mmproj.map((p) => (
                          <option key={p} value={p}>
                            mmproj: {basenameOf(p)}
                          </option>
                        ))}
                      </select>
                    )}

                    {(useDraft && auxCatalog.draft.length > 0) && (
                      <select
                        aria-label="Draft model override"
                        value={draftOverride}
                        onChange={(e) => setDraftOverride(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-[11px] font-mono bg-slate-50 dark:bg-slate-950 text-slate-800 dark:text-slate-200 border border-slate-200 dark:border-slate-800 rounded"
                      >
                        <option value="">draft: auto ({basenameOf(effectiveDraftDisplay) || 'none'})</option>
                        {auxCatalog.draft.map((p) => (
                          <option key={p} value={p}>
                            draft: {basenameOf(p)}
                          </option>
                        ))}
                      </select>
                    )}

                    {(useLora && auxCatalog.lora.length > 0) && (
                      <select
                        aria-label="LoRA adapter override"
                        value={loraOverride}
                        onChange={(e) => setLoraOverride(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-[11px] font-mono bg-slate-50 dark:bg-slate-950 text-slate-800 dark:text-slate-200 border border-slate-200 dark:border-slate-800 rounded"
                      >
                        <option value="">lora: auto ({basenameOf(effectiveLoraDisplay) || 'none'})</option>
                        {auxCatalog.lora.map((p) => (
                          <option key={p} value={p}>
                            lora: {basenameOf(p)}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div className="space-y-1">
                      <label htmlFor="goal-select" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Objective (--goal)
                      </label>
                      <select
                        id="goal-select"
                        value={goal}
                        onChange={(e) => setGoal(e.target.value as typeof goal)}
                        className="w-full px-3 py-2 text-xs bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                      >
                        <option value="balanced">balanced</option>
                        <option value="throughput">throughput</option>
                        <option value="latency">latency</option>
                        <option value="quality">quality</option>
                      </select>
                    </div>

                    <div className="space-y-1">
                      <label htmlFor="ctx-select" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Context (--ctx-size)
                      </label>
                      <select
                        id="ctx-select"
                        value={ctxSize}
                        onChange={(e) => setCtxSize(Number(e.target.value))}
                        className="w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                      >
                        {contextOptions.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-3">
                    <div className="space-y-1">
                      <label htmlFor="probes-input" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Max Probes
                      </label>
                      <input
                        id="probes-input"
                        type="number"
                        min={1}
                        max={12}
                        value={maxProbes}
                        onChange={(e) => setMaxProbes(Math.max(1, Math.min(12, Number(e.target.value) || 1)))}
                        className="w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md tabular-nums focus:outline-none focus:ring-2 focus:ring-blue-600"
                      />
                    </div>

                    <div className="space-y-1">
                      <label htmlFor="verbose-select" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Verbosity (-v)
                      </label>
                      <select
                        id="verbose-select"
                        value={verbosity}
                        onChange={(e) => setVerbosity(Number(e.target.value))}
                        className="w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                      >
                        <option value={0}>0 (Quiet)</option>
                        <option value={1}>1 (Normal)</option>
                        <option value={2}>2 (Detailed)</option>
                        <option value={3}>3 (Trace)</option>
                      </select>
                    </div>

                    <div className="space-y-1">
                      <label htmlFor="format-select" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Output Format
                      </label>
                      <select
                        id="format-select"
                        value={format}
                        onChange={(e) => setFormat(e.target.value as typeof format)}
                        className="w-full px-3 py-2 text-xs bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                      >
                        <option value="both">JSON + YAML</option>
                        <option value="json">JSON only</option>
                        <option value="yaml">YAML only</option>
                      </select>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <label htmlFor="threads-input" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                      Force Threads (--threads, blank for auto-sweep)
                    </label>
                    <input
                      id="threads-input"
                      type="number"
                      min={1}
                      max={256}
                      placeholder="auto-discover physical vs logical cores"
                      value={threadsOverride}
                      onChange={(e) => setThreadsOverride(e.target.value)}
                      className="w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                    />
                  </div>
                </div>

                <div className="pt-2 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
                  <span className="truncate" title={runResult?.reportPath || reportsDir}>
                    Reports: <span className="font-mono">{runResult?.reportPath || reportsDir}</span>
                  </span>
                  <div className="flex items-center gap-3 shrink-0">
                    <button
                      type="button"
                      onClick={() => executeCli(true)}
                      disabled={isRunning}
                      className="font-medium text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white whitespace-nowrap"
                    >
                      Dry-Run
                    </button>
                    <button
                      type="button"
                      onClick={() => executeCli(false)}
                      disabled={isRunning}
                      className="font-medium text-blue-600 dark:text-blue-400 hover:text-blue-700 dark:hover:text-blue-300 whitespace-nowrap"
                    >
                      {isRunning ? 'Executing...' : 'Run Live'}
                    </button>
                  </div>
                </div>
              </div>

              {/* Discovered Hardware + Winning Args Card */}
              <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 flex flex-col justify-between space-y-6">
                <div className="space-y-4">
                  <div className="flex items-center justify-between gap-4">
                    <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                      <Cpu className="w-4 h-4 text-slate-500 dark:text-slate-400" />
                      <span>Auto-Discovered Hardware & Recommended Command</span>
                      {parsedConfig && (
                        <span
                          className={`text-[11px] font-mono font-medium ${
                            parsedConfig.status && parsedConfig.status !== 'completed'
                              ? 'text-rose-600 dark:text-rose-400'
                              : parsedConfig.dry_run
                                ? 'text-amber-600 dark:text-amber-400'
                                : 'text-emerald-700 dark:text-emerald-400'
                          }`}
                        >
                          [{parsedConfig.dry_run ? 'DRY-RUN' : 'LIVE BENCHMARK'}
                          {parsedConfig.status && parsedConfig.status !== 'completed'
                            ? ` · PARTIAL ${parsedConfig.completed_steps ?? parsedConfig.probes.length}/${parsedConfig.total_steps ?? '?'}`
                            : ''}]
                        </span>
                      )}
                    </div>
                    {runResult?.reportPath && (
                      <span className="font-mono text-xs text-slate-500 dark:text-slate-400 truncate" title={runResult.reportPath}>
                        {runResult.reportPath}
                      </span>
                    )}
                  </div>

                  {parsedConfig ? (
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-3 border-y border-slate-100 dark:border-slate-800 tabular-nums">
                      <div>
                        <span className="text-xs text-slate-500 dark:text-slate-400 block">Host CPU</span>
                        <span
                          className="text-sm font-medium text-slate-900 dark:text-slate-100 truncate block"
                          title={parsedConfig.hardware.cpu_model}
                        >
                          {parsedConfig.hardware.physical_cores}C / {parsedConfig.hardware.logical_threads}T ({parsedConfig.hardware.arch})
                        </span>
                      </div>
                      <div>
                        <span className="text-xs text-slate-500 dark:text-slate-400 block">System RAM</span>
                        <span className="text-sm font-medium text-slate-900 dark:text-slate-100">
                          {parsedConfig.hardware.ram_total_gb.toFixed(1)} GB
                        </span>
                      </div>
                      <div>
                        <span className="text-xs text-slate-500 dark:text-slate-400 block">Backend</span>
                        <span className="text-sm font-medium text-slate-900 dark:text-slate-100 uppercase">
                          {parsedConfig.hardware.primary_backend}
                        </span>
                      </div>
                      <div>
                        <span className="text-xs text-slate-500 dark:text-slate-400 block">Model Layers</span>
                        <span className="text-sm font-medium text-slate-900 dark:text-slate-100">
                          {parsedConfig.model.layers} ({parsedConfig.model.quantization})
                        </span>
                      </div>
                    </div>
                  ) : (
                    <div className="py-6 text-xs text-slate-500 dark:text-slate-400">
                      Executing hardware discovery and GGUF inspection...
                    </div>
                  )}

                  {parsedConfig && (
                    <div className="space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                            {inspectedProbe ? `Probe Command: ${inspectedProbe.id}` : 'Optimal `llama-server` Arguments'}
                          </span>
                          {parsedConfig.probes.length > 0 && (
                            <select
                              aria-label="Inspect probe llama-server arguments"
                              value={selectedCmdProbeId}
                              onChange={(e) => setSelectedCmdProbeId(e.target.value)}
                              className="px-2 py-1 text-[11px] font-mono bg-slate-50 dark:bg-slate-950 text-slate-800 dark:text-slate-200 border border-slate-200 dark:border-slate-800 rounded focus:outline-none focus:ring-2 focus:ring-blue-600 max-w-[300px]"
                            >
                              <option value="">
                                ★ Optimal Winner ({parsedConfig.optimal_config.probe_id})
                              </option>
                              {parsedConfig.probes.map((p) => (
                                <option key={p.id} value={p.id}>
                                  {p.id === parsedConfig.optimal_config.probe_id ? '★ ' : ''}
                                  {p.id} · {p.avg_eval_tok_s.toFixed(1)} tok/s · score {p.efficiency_score.toFixed(1)}
                                </option>
                              ))}
                            </select>
                          )}
                          {inspectedProbe && inspectedProbe.id !== parsedConfig.optimal_config.probe_id && (
                            <button
                              type="button"
                              onClick={() => setSelectedCmdProbeId('')}
                              className="text-[11px] text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap"
                            >
                              Reset to Winner
                            </button>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => copyText('optimal-cmd', activeWorkbenchCommand)}
                          className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 whitespace-nowrap shrink-0"
                        >
                          {copiedKey === 'optimal-cmd' ? (
                            <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                          ) : (
                            <Copy className="w-3.5 h-3.5" />
                          )}
                          <span>{copiedKey === 'optimal-cmd' ? 'Copied' : 'Copy Command'}</span>
                        </button>
                      </div>
                      {inspectedProbe && inspectedProbe.id !== parsedConfig.optimal_config.probe_id && (
                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] font-mono text-amber-700 dark:text-amber-300 bg-amber-50/70 dark:bg-amber-950/30 border border-amber-200/80 dark:border-amber-900/50 rounded px-2.5 py-1">
                          <span>[NON-OPTIMAL PROBE]</span>
                          <span>q-bench: {inspectedProbe.tests_passed}/{inspectedProbe.tests_total}</span>
                          <span>gen: {inspectedProbe.avg_eval_tok_s.toFixed(1)} tok/s</span>
                          <span>score: {inspectedProbe.efficiency_score.toFixed(1)}</span>
                          {inspectedProbe.failure_reason && (
                            <span className="text-rose-600 dark:text-rose-400">note: {inspectedProbe.failure_reason}</span>
                          )}
                        </div>
                      )}
                      <pre className="p-3.5 bg-slate-100 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded-md font-mono text-xs overflow-x-auto leading-relaxed whitespace-pre-wrap break-all">
                        {activeWorkbenchCommand}
                      </pre>
                    </div>
                  )}
                </div>

                {parsedConfig && (
                  <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-slate-100 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-400">
                    <span>
                      Prompt eval:{' '}
                      <strong className="font-mono text-slate-900 dark:text-slate-100">
                        {parsedConfig.benchmark_metrics.avg_prompt_tok_s.toFixed(1)} tok/s
                      </strong>
                      {' · '}
                      Peak memory:{' '}
                      <strong className="font-mono text-slate-900 dark:text-slate-100">
                        {parsedConfig.benchmark_metrics.peak_memory_mb.toFixed(0)} MB
                      </strong>
                      {parsedConfig.optimal_config.spec_type && (
                        <>
                          {' · '}
                          Spec: <strong className="font-mono text-slate-900 dark:text-slate-100">{parsedConfig.optimal_config.spec_type}</strong>
                        </>
                      )}
                      {parsedConfig.optimal_config.reasoning && (
                        <>
                          {' · '}
                          Reasoning:{' '}
                          <strong className="font-mono text-slate-900 dark:text-slate-100">
                            {parsedConfig.optimal_config.reasoning === 'on'
                              ? `on (${parsedConfig.optimal_config.reasoning_effort || 'default'}, ${
                                  (parsedConfig.optimal_config.reasoning_budget ?? -1) >= 0
                                    ? `${parsedConfig.optimal_config.reasoning_budget}t`
                                    : 'unbounded'
                                })`
                              : parsedConfig.optimal_config.reasoning}
                          </strong>
                        </>
                      )}
                    </span>
                    <button
                      type="button"
                      onClick={() => setSection('artifacts')}
                      className="font-medium text-blue-600 dark:text-blue-400 hover:text-blue-700 dark:hover:text-blue-300 whitespace-nowrap shrink-0"
                    >
                      Inspect Full Rationale Report
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Live Colored Terminal Log Stream */}
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                  <Terminal className="w-4 h-4 text-slate-500 dark:text-slate-400" />
                  <span>Live CLI Execution Output (Timestamps, Step ETA, Full ETA & Progress Bar)</span>
                </div>
                {runResult && (
                  <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                    {isRunning ? 'Status: running...' : `Exit code: ${runResult.exitCode}`}
                  </span>
                )}
              </div>
              <AnsiLogViewer
                output={runResult?.rawOutput || ''}
                command={runResult?.command}
                isRunning={isRunning}
              />
            </div>

            {savedReports.length > 0 && (
              <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-3">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      Saved Reports &amp; Resumable Checkpoints
                    </h2>
                    <p className="text-xs text-slate-500 dark:text-slate-400">
                      Per-step incremental progress and <code className="font-mono">llama-opt.log</code> files saved under <code className="font-mono">{reportsDir}</code>.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => refreshSavedReports()}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 rounded-md"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    <span>Refresh</span>
                  </button>
                </div>

                <div className="divide-y divide-slate-100 dark:divide-slate-800">
                  {savedReports.slice(0, 8).map((r) => (
                    <div
                      key={r.folder}
                      className="py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs"
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex flex-wrap items-center gap-2 font-mono">
                          <span className="font-semibold text-slate-900 dark:text-slate-100">
                            {r.folder}
                          </span>
                          <span
                            className={`px-1.5 py-0.5 text-[10px] rounded ${
                              r.status === 'completed'
                                ? 'bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400'
                                : 'bg-amber-50 dark:bg-amber-950/60 text-amber-700 dark:text-amber-400'
                            }`}
                          >
                            {r.status} ({r.completedSteps}/{r.totalSteps || '?'})
                          </span>
                          <span className="text-slate-500 dark:text-slate-400">
                            {r.dryRun ? 'dry-run' : 'live'} · {r.goal}
                          </span>
                        </div>
                        <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 truncate">
                          {r.model ? basenameOf(r.model) : 'unknown model'} · {r.elapsedSec.toFixed(0)}s · {r.updatedAt}
                        </div>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        {r.hasLog && (
                          <button
                            type="button"
                            disabled={loadingSavedReport === r.folder}
                            onClick={() => loadSavedReport(r.folder, 'artifacts', 'llama-opt.log')}
                            className="px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
                          >
                            Log
                          </button>
                        )}
                        {(r.hasReport || r.hasLog) && (
                          <button
                            type="button"
                            disabled={loadingSavedReport === r.folder}
                            onClick={() => loadSavedReport(r.folder, r.hasReport ? 'matrix' : 'artifacts')}
                            className="px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
                          >
                            Load
                          </button>
                        )}
                        {r.resumable && (
                          <button
                            type="button"
                            disabled={isRunning}
                            onClick={() => executeCli(r.dryRun, {resumeFolder: r.folder})}
                            className="px-2.5 py-1 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap"
                          >
                            Resume
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </div>
        )}

        {section === 'catalog' && (
          <section className="space-y-6">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-base font-semibold text-slate-900 dark:text-slate-100">
                    <Layers className="w-4 h-4 text-slate-500 dark:text-slate-400" />
                    <span>GGUF Model &amp; Auxiliary Catalog</span>
                  </div>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Review auto-detected roles (base model vs speculative draft, vision mmproj, LoRA adapter) and assign auxiliaries to their parent model. Updates save directly to <code className="font-mono">llama-opt.config.json</code> and refresh <code className="font-mono">llama-opt.models-cache.json</code>.
                  </p>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => scanModelsDir(modelsDir, true)}
                    disabled={!modelsDir.trim() || scanStatus.loading}
                    className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-100 border border-slate-200 dark:border-slate-700 rounded-md disabled:opacity-50 whitespace-nowrap"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${scanStatus.loading ? 'animate-spin' : ''}`} />
                    <span>{scanStatus.loading ? 'Scanning...' : 'Re-scan Disk'}</span>
                  </button>
                </div>
              </div>

              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-2 border-t border-slate-100 dark:border-slate-800">
                <input
                  type="text"
                  value={catalogSearch}
                  onChange={(e) => setCatalogSearch(e.target.value)}
                  placeholder="Filter by filename, architecture, role, or parent..."
                  className="w-full sm:w-80 px-3 py-1.5 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 border border-slate-200 dark:border-slate-800 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
                />

                <div className="inline-flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 rounded-lg shrink-0">
                  {(
                    [
                      ['all', `All (${allFiles.length})`],
                      ['models', `Base Models (${allFiles.filter((f) => f.effective_role === 'model').length})`],
                      ['aux', `Aux / Hidden (${allFiles.filter((f) => f.effective_role !== 'model').length})`],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setCatalogFilter(key)}
                      className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                        catalogFilter === key
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {allFiles.length === 0 ? (
              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-8 text-center space-y-3">
                <p className="text-sm text-slate-600 dark:text-slate-400">
                  {modelsDir.trim()
                    ? 'No GGUF catalog entries cached yet. Run Re-scan Disk to inspect files and populate model cards.'
                    : 'Enter your Models Directory in the Workbench tab and click Scan first.'}
                </p>
                {modelsDir.trim() && (
                  <button
                    type="button"
                    onClick={() => scanModelsDir(modelsDir, true)}
                    disabled={scanStatus.loading}
                    className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${scanStatus.loading ? 'animate-spin' : ''}`} />
                    <span>Scan Directory Now</span>
                  </button>
                )}
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {filteredCatalogFiles.map((file) => {
                  const isBaseModel = file.effective_role === 'model';
                  const isAux =
                    file.effective_role === 'draft' ||
                    file.effective_role === 'mmproj' ||
                    file.effective_role === 'lora';
                  const baseModelMeta = isBaseModel
                    ? scannedModels.find((m) => m.path === file.path || m.filename === file.filename)
                    : undefined;
                  const roleOverrideActive = file.effective_role !== file.detected_role;
                  const sizeLabel =
                    file.size_mb >= 1024 ? `${(file.size_mb / 1024).toFixed(2)} GB` : `${file.size_mb.toFixed(0)} MB`;
                  const isSaving = savingOverrideKey === file.filename;

                  return (
                    <div
                      key={file.path}
                      className={`bg-white dark:bg-slate-900 border rounded-lg p-4 flex flex-col justify-between space-y-4 ${
                        file.effective_role === 'ignored'
                          ? 'border-slate-200/70 dark:border-slate-800/60 opacity-65'
                          : isBaseModel
                            ? 'border-slate-200 dark:border-slate-800'
                            : 'border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-900/80'
                      }`}
                    >
                      <div className="space-y-2">
                        <div className="flex items-start justify-between gap-2">
                          <h3
                            className="font-mono text-xs font-semibold text-slate-900 dark:text-slate-100 break-all"
                            title={file.path}
                          >
                            {file.filename}
                          </h3>
                        </div>

                        <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                          {[
                            sizeLabel,
                            file.architecture || 'unknown',
                            `${file.layers}L`,
                            file.quantization || 'GGUF',
                            file.has_embedded_mtp ? `MTP(${file.nextn_predict_layers}L)` : null,
                          ]
                            .filter(Boolean)
                            .join(' · ')}
                        </div>

                        <div className="text-[11px] text-slate-500 dark:text-slate-400">
                          Detected: <span className="font-mono">{file.detected_role}</span>
                          {roleOverrideActive && (
                            <span className="text-blue-600 dark:text-blue-400"> (override active)</span>
                          )}
                        </div>

                        {isBaseModel && baseModelMeta && (
                          <div className="pt-2 border-t border-slate-100 dark:border-slate-800 space-y-1 text-[11px] text-slate-600 dark:text-slate-400">
                            <div className="truncate" title={baseModelMeta.discovered_mmproj}>
                              Vision:{' '}
                              <span className="font-mono text-slate-800 dark:text-slate-200">
                                {baseModelMeta.discovered_mmproj ? basenameOf(baseModelMeta.discovered_mmproj) : 'none'}
                              </span>
                            </div>
                            <div className="truncate" title={baseModelMeta.discovered_draft}>
                              Draft:{' '}
                              <span className="font-mono text-slate-800 dark:text-slate-200">
                                {baseModelMeta.discovered_draft
                                  ? basenameOf(baseModelMeta.discovered_draft)
                                  : baseModelMeta.has_embedded_mtp
                                    ? 'embedded MTP'
                                    : 'none'}
                              </span>
                            </div>
                            <div
                              className="truncate"
                              title={baseModelMeta.discovered_loras.map((p) => basenameOf(p)).join(', ')}
                            >
                              LoRA:{' '}
                              <span className="font-mono text-slate-800 dark:text-slate-200">
                                {baseModelMeta.discovered_loras.length > 0
                                  ? baseModelMeta.discovered_loras.map((p) => basenameOf(p)).join(', ')
                                  : 'none'}
                              </span>
                            </div>
                          </div>
                        )}
                      </div>

                      <div className="space-y-2 pt-2 border-t border-slate-100 dark:border-slate-800">
                        <div className="space-y-1">
                          <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400">
                            File Role
                          </label>
                          <select
                            value={roleOverrideActive || file.override_parent ? file.effective_role : ''}
                            disabled={isSaving}
                            onChange={(e) => {
                              const nextRole = e.target.value;
                              const nextParent = nextRole === 'model' || nextRole === 'ignored' ? '' : file.override_parent;
                              updateCatalogOverride(file.filename, nextRole, nextParent);
                            }}
                            className="w-full px-2.5 py-1.5 text-xs bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded focus:outline-none focus:ring-2 focus:ring-blue-600"
                          >
                            <option value="">Auto ({file.detected_role})</option>
                            <option value="model">Base Model (show in selector)</option>
                            <option value="draft">Auxiliary: Speculative Draft (-md)</option>
                            <option value="mmproj">Auxiliary: Vision Projector (--mmproj)</option>
                            <option value="lora">Auxiliary: LoRA Adapter (--lora)</option>
                            <option value="ignored">Hidden / Ignore</option>
                          </select>
                        </div>

                        {isAux && (
                          <div className="space-y-1">
                            <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400">
                              Belongs to Parent Model
                            </label>
                            <select
                              value={file.override_parent || ''}
                              disabled={isSaving}
                              onChange={(e) => {
                                const nextParent = e.target.value;
                                updateCatalogOverride(file.filename, file.effective_role, nextParent);
                              }}
                              className="w-full px-2.5 py-1.5 text-xs font-mono bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded focus:outline-none focus:ring-2 focus:ring-blue-600"
                            >
                              <option value="">
                                Auto-match ({file.resolved_parent ? file.resolved_parent : 'none'})
                              </option>
                              <option value="none">Unassigned (do not auto-attach)</option>
                              <option value="*">All Base Models (*)</option>
                              {scannedModels.map((bm) => (
                                <option key={bm.path} value={bm.filename}>
                                  {bm.filename}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}

                        {isBaseModel && (
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedModelKey(file.path);
                              setSection('workbench');
                            }}
                            className="w-full px-3 py-1.5 text-xs font-medium text-blue-600 dark:text-blue-400 hover:bg-blue-50 dark:hover:bg-blue-950/40 border border-blue-200 dark:border-blue-900/60 rounded transition-colors"
                          >
                            Use in Workbench
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        )}

        {section === 'matrix' && (
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <span>Probe Matrix & Unit-Test Benchmark</span>
                  {parsedConfig && (
                    <span
                      className={`text-xs font-mono font-medium ${
                        parsedConfig.dry_run
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-emerald-700 dark:text-emerald-400'
                      }`}
                    >
                      ({parsedConfig.dry_run ? 'Simulated Dry-Run Estimates' : 'Live llama-server Measurements'})
                    </span>
                  )}
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Evaluated with migfig/q-bench ES module tasks (cg-lru-ttl, cg-anti-hack-parser, cg-reactive-dag-scheduler · 135 pts across AST/lint, 21 unit tests, and 3 workload traces).
                </p>
              </div>
              <div className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 rounded-lg shrink-0">
                {(
                  [
                    ['efficiency_score', 'Score'],
                    ['avg_eval_tok_s', 'Gen tok/s'],
                    ['avg_ttft_ms', 'Lowest TTFT'],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setSortBy(key)}
                    className={`inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      sortBy === key
                        ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm'
                        : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                    }`}
                  >
                    <ArrowUpDown className="w-3 h-3" />
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 text-xs font-medium text-slate-600 dark:text-slate-400">
                    <th className="py-3 px-4">Probe ID</th>
                    <th className="py-3 px-3">Threads</th>
                    <th className="py-3 px-3">Offload / Fit</th>
                    <th className="py-3 px-3">Batch / UBatch</th>
                    <th className="py-3 px-3">FA</th>
                    <th className="py-3 px-3">KV / Aux</th>
                    <th className="py-3 px-3">Sampling</th>
                    <th className="py-3 px-3">q-bench</th>
                    <th className="py-3 px-3 text-right">Gen tok/s</th>
                    <th className="py-3 px-3 text-right">Prompt tok/s</th>
                    <th className="py-3 px-3 text-right">TTFT</th>
                    <th className="py-3 px-4 text-right">Score</th>
                    <th className="py-3 px-4 text-right">CLI Args</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800 text-xs tabular-nums">
                  {sortedProbes.map((p) => {
                    const isWinner = parsedConfig?.optimal_config.probe_id === p.id;
                    const allPass = p.tests_passed === p.tests_total;
                    const isExpanded = Boolean(expandedProbeIds[p.id]);
                    const probeCmd = getProbeCommand(p);
                    const offloadSummary = [
                      `ngl=${p.n_gpu_layers}`,
                      p.fit ? `fit=${p.fit_target_mb ?? 1024}` : null,
                      p.n_cpu_moe !== undefined && p.n_cpu_moe >= 0 ? `ncmoe=${p.n_cpu_moe}` : null,
                      p.override_tensor ? `ot=${p.override_tensor}` : null,
                    ]
                      .filter(Boolean)
                      .join(' · ');
                    const auxFlags = [
                      p.spec_type ? p.spec_type : p.draft_model_path ? 'draft' : null,
                      p.mmproj_path ? 'mmproj' : null,
                      p.lora_path ? 'lora' : null,
                    ]
                      .filter(Boolean)
                      .join('+');
                    return (
                      <React.Fragment key={p.id}>
                        <tr
                          className={
                            isWinner
                              ? 'bg-blue-50/60 dark:bg-blue-950/40'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                          }
                        >
                          <td className="py-3 px-4 font-mono font-medium text-slate-900 dark:text-slate-100">
                            <div>{p.id}</div>
                            <div className="font-sans font-normal text-[11px] text-slate-500 dark:text-slate-400">
                              {p.label}
                            </div>
                          </td>
                          <td className="py-3 px-3 font-mono text-slate-700 dark:text-slate-300">
                            {p.threads}/{p.threads_batch}
                          </td>
                          <td className="py-3 px-3 font-mono text-slate-700 dark:text-slate-300">{offloadSummary}</td>
                          <td className="py-3 px-3 font-mono text-slate-700 dark:text-slate-300">
                            {p.batch_size}/{p.ubatch_size}
                          </td>
                          <td className="py-3 px-3 font-mono text-slate-700 dark:text-slate-300">
                            {p.flash_attn ? 'on' : 'off'}
                          </td>
                          <td className="py-3 px-3 font-mono text-slate-700 dark:text-slate-300">
                            <div>
                              {p.cache_type_k}
                              {p.kv_offload === false ? '/cpu' : ''}
                              {p.kv_unified === 'on' ? '/kvu' : ''}
                            </div>
                            {auxFlags && (
                              <div className="text-[10px] text-blue-700 dark:text-blue-400">{auxFlags}</div>
                            )}
                          </td>
                          <td className="py-3 px-3 font-mono text-slate-700 dark:text-slate-300">
                            <div>t={p.temp?.toFixed(2) ?? '0.10'} k={p.top_k ?? 40}</div>
                            {p.reasoning && (
                              <div
                                className={`text-[10px] ${
                                  p.reasoning === 'on'
                                    ? 'text-blue-700 dark:text-blue-400'
                                    : 'text-slate-500 dark:text-slate-400'
                                }`}
                              >
                                {p.reasoning === 'on'
                                  ? `reason=${p.reasoning_effort || 'on'}${
                                      (p.reasoning_budget ?? -1) >= 0 ? `/${p.reasoning_budget}t` : ''
                                    }`
                                  : `reason=${p.reasoning}`}
                              </div>
                            )}
                          </td>
                          <td
                            className={`py-3 px-3 font-mono font-medium ${
                              allPass ? 'text-emerald-700 dark:text-emerald-400' : 'text-amber-700 dark:text-amber-400'
                            }`}
                          >
                            {p.earned_points !== undefined
                              ? `${p.earned_points.toFixed(0)}/${(p.max_points ?? 135).toFixed(0)}`
                              : `${p.tests_passed}/${p.tests_total}`}{' '}
                            ({Math.round(p.quality_score * 100)}%)
                          </td>
                          <td className="py-3 px-3 font-mono text-right text-slate-900 dark:text-slate-100">
                            {p.avg_eval_tok_s.toFixed(1)}
                          </td>
                          <td className="py-3 px-3 font-mono text-right text-slate-700 dark:text-slate-300">
                            {p.avg_prompt_tok_s.toFixed(1)}
                          </td>
                          <td className="py-3 px-3 font-mono text-right text-slate-700 dark:text-slate-300">
                            {p.avg_ttft_ms.toFixed(0)} ms
                          </td>
                          <td className="py-3 px-4 font-mono text-right font-semibold text-slate-900 dark:text-slate-100">
                            {p.efficiency_score.toFixed(1)}
                          </td>
                          <td className="py-3 px-4 text-right whitespace-nowrap">
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() => copyText(`probe-cmd-${p.id}`, probeCmd)}
                                title={`Copy CLI command for ${p.id}`}
                                className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 rounded transition-colors"
                              >
                                {copiedKey === `probe-cmd-${p.id}` ? (
                                  <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                                ) : (
                                  <Copy className="w-3 h-3" />
                                )}
                                <span>{copiedKey === `probe-cmd-${p.id}` ? 'Copied' : 'Copy'}</span>
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  setExpandedProbeIds((prev) => ({...prev, [p.id]: !prev[p.id]}))
                                }
                                title="Show/hide exact llama-server CLI arguments"
                                className="inline-flex items-center gap-0.5 px-2 py-1 text-[11px] font-medium text-blue-600 dark:text-blue-400 hover:bg-blue-50 dark:hover:bg-blue-950/50 rounded transition-colors"
                              >
                                <span>Args</span>
                                {isExpanded ? (
                                  <ChevronUp className="w-3 h-3" />
                                ) : (
                                  <ChevronDown className="w-3 h-3" />
                                )}
                              </button>
                            </div>
                          </td>
                        </tr>
                        {isExpanded && (
                          <tr className="bg-slate-50/90 dark:bg-slate-950/70">
                            <td colSpan={13} className="px-4 py-3">
                              <div className="space-y-2">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex items-center gap-2 text-[11px] font-mono text-slate-600 dark:text-slate-400">
                                    <span className="font-semibold text-slate-800 dark:text-slate-200">
                                      Exact `llama-server` Command ({p.id})
                                    </span>
                                    {p.failure_reason && (
                                      <span className="text-rose-600 dark:text-rose-400">
                                        · Error: {p.failure_reason}
                                      </span>
                                    )}
                                  </div>
                                  <div className="flex items-center gap-2">
                                    <button
                                      type="button"
                                      onClick={() => {
                                        setSelectedCmdProbeId(p.id);
                                        setSection('workbench');
                                      }}
                                      className="text-[11px] font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap"
                                    >
                                      Load in Workbench
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() => copyText(`probe-drawer-${p.id}`, probeCmd)}
                                      className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium text-slate-700 dark:text-slate-200 border border-slate-200 dark:border-slate-700 rounded hover:bg-white dark:hover:bg-slate-800 whitespace-nowrap"
                                    >
                                      {copiedKey === `probe-drawer-${p.id}` ? (
                                        <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                                      ) : (
                                        <Copy className="w-3 h-3" />
                                      )}
                                      <span>{copiedKey === `probe-drawer-${p.id}` ? 'Copied' : 'Copy Command'}</span>
                                    </button>
                                  </div>
                                </div>
                                <pre className="p-3 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 rounded font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all">
                                  {probeCmd}
                                </pre>
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                  {sortedProbes.length === 0 && (
                    <tr>
                      <td colSpan={13} className="py-8 text-center text-slate-500 dark:text-slate-400">
                        Run a probe session to populate comparison metrics.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {section === 'artifacts' && (
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 rounded-lg overflow-x-auto">
                {(
                  [
                    'REPORT.md',
                    'llama-server-config.json',
                    'llama-server-config.yaml',
                    'run-llama-server.sh',
                    'llama-opt.log',
                  ] as ArtifactTab[]
                ).map((tab) => {
                  const available = Boolean(runResult?.files?.[tab]);
                  return (
                    <button
                      key={tab}
                      type="button"
                      disabled={!available}
                      onClick={() => setArtifactTab(tab)}
                      className={`px-3 py-1.5 text-xs font-mono rounded-md transition-colors whitespace-nowrap shrink-0 disabled:opacity-40 ${
                        artifactTab === tab
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm font-medium'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      {tab}
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-3 shrink-0 flex-wrap">
                {runResult?.reportPath && (
                  <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
                    {runResult.reportPath}
                  </span>
                )}
                {artifactTab === 'REPORT.md' && runResult?.files?.['REPORT.md'] && (
                  <div className="inline-flex items-center gap-1 p-0.5 bg-slate-100 dark:bg-slate-800 rounded-md">
                    <button
                      type="button"
                      onClick={() => setMarkdownViewMode('preview')}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                        markdownViewMode === 'preview'
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      <Eye className="w-3.5 h-3.5" />
                      <span>Markdown</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setMarkdownViewMode('raw')}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                        markdownViewMode === 'raw'
                          ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      <Code className="w-3.5 h-3.5" />
                      <span>Raw</span>
                    </button>
                  </div>
                )}
                {runResult?.files?.[artifactTab] && (
                  <button
                    type="button"
                    onClick={() => copyText(artifactTab, runResult.files[artifactTab])}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                  >
                    {copiedKey === artifactTab ? (
                      <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                    ) : (
                      <Copy className="w-3.5 h-3.5" />
                    )}
                    <span>{copiedKey === artifactTab ? 'Copied' : 'Copy File'}</span>
                  </button>
                )}
              </div>
            </div>

            {artifactTab === 'REPORT.md' &&
            markdownViewMode === 'preview' &&
            runResult?.files?.['REPORT.md'] ? (
              <div className="p-6 md:p-8 bg-white dark:bg-slate-950 text-slate-800 dark:text-slate-200 max-h-[680px] overflow-y-auto leading-relaxed text-sm space-y-3">
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    h1: ({children}) => (
                      <h1 className="text-xl font-bold text-slate-900 dark:text-slate-100 pb-2 mb-3 border-b border-slate-200 dark:border-slate-800">
                        {children}
                      </h1>
                    ),
                    h2: ({children}) => (
                      <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100 mt-6 mb-2 pt-3 border-t border-slate-100 dark:border-slate-800/80">
                        {children}
                      </h2>
                    ),
                    h3: ({children}) => (
                      <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mt-4 mb-1.5">
                        {children}
                      </h3>
                    ),
                    p: ({children}) => <p className="text-sm text-slate-700 dark:text-slate-300 leading-6 my-2">{children}</p>,
                    ul: ({children}) => <ul className="list-disc pl-5 my-2 space-y-1 text-slate-700 dark:text-slate-300">{children}</ul>,
                    ol: ({children}) => <ol className="list-decimal pl-5 my-2 space-y-1 text-slate-700 dark:text-slate-300">{children}</ol>,
                    li: ({children}) => <li className="text-sm leading-6">{children}</li>,
                    blockquote: ({children}) => (
                      <blockquote className="border-l-4 border-blue-500/70 pl-4 py-1 my-3 text-slate-600 dark:text-slate-400 bg-slate-50 dark:bg-slate-900/60 rounded-r">
                        {children}
                      </blockquote>
                    ),
                    table: ({children}) => (
                      <div className="my-4 overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
                        <table className="w-full text-left border-collapse text-xs tabular-nums">{children}</table>
                      </div>
                    ),
                    thead: ({children}) => (
                      <thead className="bg-slate-50 dark:bg-slate-900 border-b border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300">
                        {children}
                      </thead>
                    ),
                    th: ({children}) => <th className="py-2.5 px-3 font-semibold whitespace-nowrap">{children}</th>,
                    td: ({children}) => (
                      <td className="py-2 px-3 border-t border-slate-100 dark:border-slate-800/80 text-slate-700 dark:text-slate-300">
                        {children}
                      </td>
                    ),
                    pre: ({children}) => (
                      <pre className="my-3 p-4 rounded-lg bg-slate-100 dark:bg-slate-900 text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-800 font-mono text-xs overflow-x-auto leading-relaxed [&>code]:bg-transparent [&>code]:p-0 [&>code]:rounded-none [&>code]:text-inherit">
                        {children}
                      </pre>
                    ),
                    code: ({children, className}) => (
                      <code
                        className={
                          className ||
                          'px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-900 dark:text-slate-100 font-mono text-[12px]'
                        }
                      >
                        {children}
                      </code>
                    ),
                    strong: ({children}) => (
                      <strong className="font-semibold text-slate-900 dark:text-slate-100">{children}</strong>
                    ),
                    hr: () => <hr className="my-4 border-slate-200 dark:border-slate-800" />,
                  }}
                >
                  {runResult.files['REPORT.md']}
                </ReactMarkdown>
              </div>
            ) : (
              <pre className="p-6 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 font-mono text-xs leading-6 overflow-x-auto max-h-[600px] overflow-y-auto">
                {runResult?.files?.[artifactTab] || 'Artifact not generated for this format selection.'}
              </pre>
            )}
          </section>
        )}

        {section === 'source' && (
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <aside className="lg:col-span-3 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-4 space-y-3 h-fit">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-900 dark:text-slate-100 px-2">
                <FileCode2 className="w-4 h-4 text-slate-500 dark:text-slate-400" />
                <span>cli/ Directory</span>
              </div>
              <div className="space-y-0.5">
                {sourceFiles.map((file) => (
                  <button
                    key={file}
                    type="button"
                    onClick={() => setSelectedSource(file)}
                    className={`w-full text-left px-2.5 py-1.5 rounded text-xs font-mono truncate transition-colors ${
                      selectedSource === file
                        ? 'bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-300 font-medium'
                        : 'text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100'
                    }`}
                  >
                    {file}
                  </button>
                ))}
              </div>
            </aside>

            <div className="lg:col-span-9 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
                <span className="font-mono text-xs font-medium text-slate-900 dark:text-slate-100">
                  cli/{selectedSource}
                </span>
                <button
                  type="button"
                  onClick={() => copyText('src', sourceContent)}
                  className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 whitespace-nowrap shrink-0"
                >
                  {copiedKey === 'src' ? (
                    <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                  <span>{copiedKey === 'src' ? 'Copied' : 'Copy Source'}</span>
                </button>
              </div>
              <pre className="p-5 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 font-mono text-xs leading-6 overflow-x-auto max-h-[620px] overflow-y-auto">
                {sourceContent || 'Loading source file...'}
              </pre>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
