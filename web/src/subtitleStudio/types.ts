export type AcceleratorMode = 'auto' | 'colab' | 'local';
export type MvTextPresetKey = 'pop_ballad' | 'rap_fast';
export type WhisperModelName = 'large-v3-turbo' | 'large-v3' | 'medium' | 'small';
export type LanguageKey = 'th' | 'auto' | 'en';

export interface ApiSubtitleCue {
  index: number;
  start: number;
  end: number;
  text: string;
}

export interface LyricsCleanOptions {
  sliceFromLyricsHeader: boolean;
  stripBrackets: boolean;
  stripParentheses: boolean;
  stripSustainMarks: boolean;
}

export interface CleanedLyricsInfo {
  cleanedText: string;
  lines: string[];
  detectedTitle: string | null;
  slicedHeader: boolean;
  removedTagsCount: number;
}

export interface ServerHealthInfo {
  status: string;
  service: string;
  version: string;
  runtime: 'colab' | 'local';
  device: 'cuda' | 'cpu';
  compute_type: string;
  gpu_name: string | null;
  vram_gb: number | null;
  cuda12_libs_loaded?: string[];
  hardware_summary_th: string;
  ffmpeg_ready: boolean;
  supported_models: string[];
  active_jobs: number;
}

export interface EndpointCheckResult {
  online: boolean;
  subtitleReady: boolean;
  baseUrl: string;
  latencyMs: number;
  health: ServerHealthInfo | null;
  errorTh: string | null;
}

export interface PipelineJobResult {
  mode: 'lyrics_sync' | 'auto_transcribe';
  media_stem: string;
  media_duration: number;
  device_used: string;
  compute_type_used: string;
  model_used: string;
  preset_used: MvTextPresetKey;
  vocal_separated: boolean;
  raw_lyrics: string;
  cleaned_lyrics: string;
  cues: ApiSubtitleCue[];
  srt_content: string;
  vtt_content: string;
  warnings: string[];
  elapsed_sec: number;
}

export interface JobStatusResponse {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress: number;
  message_th: string;
  error_th: string | null;
  error_stage: string | null;
  result: PipelineJobResult | null;
}
