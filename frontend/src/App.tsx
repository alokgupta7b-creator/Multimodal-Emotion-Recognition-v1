import { memo, useEffect, useMemo, useRef, useState } from "react";
import { createRequestScope, createRetryableExecution } from "./retry";
import {
  Activity,
  AudioLines,
  Check,
  ChevronDown,
  CircleAlert,
  Film,
  Gauge,
  Mic2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Type,
  Upload,
  Video,
  Volume2,
  X,
} from "lucide-react";
import {
  classifyInputError,
  formatFusionMethod,
  getModelStatus,
  predictFile,
  predictMultimodal,
  predictText,
  type Emotion,
  type ModelsStatus,
  type MultimodalPrediction,
  type Prediction,
} from "./api";
import { LiveAudioCapture, LiveVideoCapture } from "./LiveCapture";
import { formatProbabilityPercent, validateUploadFileSize } from "./media";

type Tab = "multimodal" | "text" | "audio" | "video";
type InputMode = "upload" | "live";

const tabs: { id: Tab; label: string; icon: typeof Sparkles; hint: string; category: string }[] = [
  { id: "multimodal", label: "Multimodal", icon: Sparkles, hint: "Combine the signals you have", category: "Text, speech & face" },
  { id: "text", label: "Text", icon: Type, hint: "Explore emotion in written words", category: "Words" },
  { id: "audio", label: "Speech", icon: AudioLines, hint: "Explore emotion in a voice recording", category: "Voice" },
  { id: "video", label: "Face", icon: Film, hint: "Explore facial cues in a video", category: "Video" },
];

function SourceSelect({
  ariaLabel,
  mode,
  onChange,
  uploadLabel,
  liveLabel,
  compact = false,
}: {
  ariaLabel: string;
  mode: InputMode;
  onChange: (next: InputMode) => void;
  uploadLabel: string;
  liveLabel: string;
  compact?: boolean;
}) {
  return (
    <div className="relative inline-flex items-center">
      <select
        aria-label={ariaLabel}
        value={mode}
        onChange={(e) => onChange(e.target.value as InputMode)}
        className={`cursor-pointer appearance-none rounded-xl border border-white/10 bg-ink/80 text-white outline-none transition hover:border-white/20 focus:border-cyan/60 ${
          compact ? "py-1.5 pl-3 pr-8 text-xs font-medium" : "w-full py-2.5 pl-3.5 pr-9 text-xs font-semibold sm:w-64"
        }`}
      >
        <option value="upload" className="bg-white text-slate-900">
          {uploadLabel}
        </option>
        <option value="live" className="bg-white text-slate-900">
          {liveLabel}
        </option>
      </select>
      <ChevronDown
        size={14}
        className="pointer-events-none absolute right-2.5 text-slate-400"
      />
    </div>
  );
}

const barColors: Record<Emotion, string> = {
  anger: "bg-coral",
  disgust: "bg-lavender",
  fear: "bg-amber-300",
  joy: "bg-cyan",
  neutral: "bg-slate-400",
  sadness: "bg-blue-400",
  surprise: "bg-pink-400",
};

function formatRule(rule?: string | null): { label: string; tone: "cyan" | "coral" | "lavender" | "slate" } {
  if (!rule) return { label: "Standard estimate", tone: "slate" };
  if (rule === "video_only_resnet18") return { label: "Face-only estimate", tone: "cyan" };
  if (rule === "audio_only_fallback") return { label: "Speech-only estimate", tone: "coral" };
  if (rule.startsWith("audio_video_")) return { label: "Speech and face combined", tone: "cyan" };
  const videoCal = rule.includes("+validated_video_calibrated")
    ? " · face cue included"
    : rule.includes("+video_advisory_only")
      ? " · face cue noted"
      : "";
  const baseRule = rule.split("+")[0];
  if (baseRule.startsWith("protected_class_lockout")) {
    const cls = baseRule.replace("protected_class_lockout_", "");
    return { label: `Text-led estimate (${cls})${videoCal}`, tone: "lavender" };
  }
  if (baseRule.startsWith("acoustic_synergy")) {
    const cls = baseRule.replace("acoustic_synergy_", "");
    return { label: `Speech-informed estimate (${cls})${videoCal}`, tone: "coral" };
  }
  if (baseRule === "text_anchor_default") {
    return { label: `Text-led estimate${videoCal}`, tone: "cyan" };
  }
  return { label: "Adaptive estimate", tone: "slate" };
}

function UncertaintyNotice({
  confidence,
  signalNote,
}: {
  confidence: number;
  signalNote?: string | null;
}) {
  const lowConfidence = confidence < 0.45;
  return (
    <div
      className={`rounded-xl border px-3.5 py-2.5 text-xs leading-relaxed ${
        lowConfidence
          ? "border-amber-400/35 bg-amber-50 text-amber-900"
          : "border-slate-200 bg-slate-50 text-slate-700"
      }`}
    >
      <p className="font-semibold">
        {lowConfidence ? "Low confidence — treat with care" : "Emotion estimate"}
      </p>
      {signalNote && <p className="mt-1 text-[11px] font-medium text-amber-900">{signalNote}</p>}
      <p className="mt-0.5 text-[11px] opacity-90">
        These scores are estimates and may be wrong, especially when cues are subtle or unclear.
        Not for medical or psychological decisions.
      </p>
    </div>
  );
}

const qualityLabels: Record<string, string> = {
  audio_duration_s: "Audio length",
  processed_duration_s: "Audio analyzed",
  trimmed_silence_s: "Silence trimmed",
  audio_rms_db: "Audio level",
  low_volume_warning: "Low volume",
  audio_low_volume_warning: "Low volume",
  estimated_snr_db: "Estimated audio clarity",
  clipping_ratio: "Clipped audio",
  speech_duration_s: "Speech detected",
  speech_ratio: "Speech in clip",
  has_insufficient_speech: "Enough speech",
  audio_has_insufficient_speech: "Enough speech",
  face_detection_coverage: "Face coverage",
  video_face_detection_coverage: "Face coverage",
  num_faces: "Face detections",
  num_sampled_frames: "Frames checked",
  mean_face_detection_confidence: "Face detection score",
  mean_face_sharpness: "Face sharpness",
  mean_face_brightness: "Face brightness",
  prediction_entropy: "Score spread",
  video_prediction_entropy: "Score spread",
  audio_quality_score: "Audio quality",
  margin_audio: "Speech score gap",
  audio_margin: "Speech score gap",
  margin_video: "Face score gap",
  video_margin: "Face score gap",
};

function qualityLabel(key: string): string {
  const normalized = key.replace(/^(audio|video)_/, "");
  return qualityLabels[key] ?? qualityLabels[normalized] ?? normalized.replaceAll("_", " ");
}

function getSignalNote(quality?: Record<string, number | null> | null, modality?: string): string | null {
  if (!quality) return null;
  const lowVol = quality.low_volume_warning ?? quality.audio_low_volume_warning ?? 0;
  const cov = quality.face_detection_coverage ?? quality.video_face_detection_coverage ?? null;
  const insufficientSpeech = quality.has_insufficient_speech ?? quality.audio_has_insufficient_speech ?? 0;
  const entropy = quality.video_prediction_entropy ?? (modality === "video" ? quality.prediction_entropy : null);
  const notes: string[] = [];
  if (Number(lowVol) >= 0.5) {
    notes.push("Low speech volume detected (< -40 dB) — voice cues may be understated.");
  }
  if (Number(insufficientSpeech) >= 0.5) {
    notes.push("Very little active speech detected — the audio emotion estimate may be unreliable.");
  }
  if (cov !== null && Number(cov) < 0.5) {
    notes.push("Partial face visibility across sampled video frames reduced visual stability.");
  }
  if (entropy !== null && Number(entropy) > 1.85) {
    notes.push("Facial expressions vary or are ambiguous across sampled frames.");
  }
  return notes.length > 0 ? notes.join(" ") : null;
}

function isSignalRejectionReason(reason?: string | null): boolean {
  if (!reason) return false;
  const lower = reason.toLowerCase();
  return !lower.startsWith("no audio file provided") && !lower.startsWith("no video file provided") && !lower.startsWith("no text input provided");
}

function App() {
  const [tab, setTab] = useState<Tab>("multimodal");
  const [status, setStatus] = useState<ModelsStatus | null>(null);
  const [statusError, setStatusError] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [multimodalPrediction, setMultimodalPrediction] = useState<MultimodalPrediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [retryAction, setRetryAction] = useState<(() => Promise<boolean>) | null>(null);
  const [requestScope] = useState(() => createRequestScope());
  const inFlightRef = useRef(false);
  const tabButtonRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const refreshStatus = async () => {
    try {
      setStatusError("");
      setStatus(await getModelStatus());
    } catch (cause) {
      setStatusError(cause instanceof Error ? cause.message : "Backend unavailable");
    }
  };

  useEffect(() => {
    void refreshStatus();
    return () => requestScope.abortActive();
  }, [requestScope]);

  const runGuarded = async (fn: () => Promise<boolean>) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      await fn();
    } finally {
      inFlightRef.current = false;
    }
  };

  const runAnalysis = async <T,>(
    operation: (signal: AbortSignal) => Promise<T>,
    onSuccess: (value: T) => void,
    fallbackError: string,
  ) => {
    if (inFlightRef.current) return;
    const execute = createRetryableExecution(
      operation,
      {
        onStart: () => {
          setLoading(true);
          setError("");
          setPrediction(null);
          setMultimodalPrediction(null);
        },
        onSuccess,
        onError: setError,
        onFinally: () => setLoading(false),
        fallbackError,
      },
      requestScope,
    );
    setRetryAction(() => execute);
    await runGuarded(execute);
  };

  const runSingle = (operation: (signal: AbortSignal) => Promise<Prediction>) =>
    runAnalysis(operation, setPrediction, "The prediction failed.");

  const runMultimodal = (text: string, audioFile: File | null, videoFile: File | null) =>
    runAnalysis(
      (signal) => predictMultimodal(text, audioFile, videoFile, { signal }),
      setMultimodalPrediction,
      "Multimodal prediction failed.",
    );

  const selectTab = (nextTab: Tab) => {
    requestScope.abortActive();
    setTab(nextTab);
    setPrediction(null);
    setMultimodalPrediction(null);
    setError("");
    setRetryAction(null);
  };

  const handleTabKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, currentIndex: number) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight") nextIndex = (currentIndex + 1) % tabs.length;
    if (event.key === "ArrowLeft") nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
    if (event.key === "Home") nextIndex = 0;
    if (event.key === "End") nextIndex = tabs.length - 1;
    if (nextIndex === null) return;
    event.preventDefault();
    selectTab(tabs[nextIndex].id);
    tabButtonRefs.current[nextIndex]?.focus();
  };

  const active = tabs.find((item) => item.id === tab)!;

  return (
    <div className="app-shell min-h-screen">
      <a
        href="#main-content"
        className="skip-link sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-cyan focus:px-4 focus:py-2 focus:text-sm focus:font-bold focus:text-ink"
      >
        Skip to main content
      </a>
      <header className="app-header mx-auto flex max-w-7xl items-center justify-between px-6 py-5 lg:px-10">
        <div className="flex items-center gap-3">
          <div aria-hidden="true" className="brand-mark flex h-10 w-10 items-center justify-center rounded-xl bg-cyan text-ink">
            <Sparkles size={21} />
          </div>
          <div>
            <p className="font-display text-sm font-bold tracking-wide text-white">Emotion Studio</p>
            <p className="text-xs text-slate-400">Multimodal emotion analysis</p>
          </div>
        </div>
        <div
          role="status"
          aria-live="polite"
          className={`service-status flex items-center gap-2 rounded-full border px-3 py-2 text-xs ${
            status?.status === "ready"
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : statusError
                ? "border-rose-200 bg-rose-50 text-rose-800"
                : "border-slate-200 bg-white text-slate-600"
          }`}
        >
          <span
            aria-hidden="true"
            className={`h-2 w-2 rounded-full ${
              status?.status === "ready" ? "bg-emerald-600" : statusError ? "bg-rose-600" : "bg-amber-500"
            }`}
          />
          {status?.status === "ready" ? "Service connected" : statusError ? "Service unavailable" : "Checking service"}
        </div>
      </header>

      <main id="main-content" className="mx-auto max-w-7xl px-6 pb-16 lg:px-10">
        <section className="hero-section grid gap-8 pb-9 pt-8 lg:grid-cols-[1.05fr_.95fr] lg:items-end">
          <div>
            <p className="eyebrow mb-3">Emotion analysis</p>
            <h1 className="max-w-3xl font-display text-4xl font-extrabold leading-tight tracking-[-.035em] text-white sm:text-5xl">
              Explore the cues<br />
              <span className="text-cyan">behind a conversation.</span>
            </h1>
            <p className="muted mt-6 max-w-xl text-base">
              Analyze words, voice, and facial cues together or one at a time. Results are estimates and can be wrong.
            </p>
          </div>
          <div role="tablist" aria-label="Choose an analysis" className="workflow-tabs panel grid grid-cols-2 gap-2 p-2 sm:grid-cols-4">
            {tabs.map(({ id, label, icon: Icon, category }, index) => (
              <button
                key={id}
                ref={(element) => {
                  tabButtonRefs.current[index] = element;
                }}
                id={`tab-${id}`}
                role="tab"
                aria-controls="workflow-panel"
                aria-selected={tab === id}
                tabIndex={tab === id ? 0 : -1}
                onClick={() => selectTab(id)}
                onKeyDown={(event) => handleTabKeyDown(event, index)}
                className={`workflow-tab rounded-xl p-3 text-left transition ${
                  tab === id ? "bg-cyan/10 text-white shadow-inner" : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <Icon size={18} aria-hidden="true" className={tab === id ? "text-cyan" : ""} />
                <p className="mt-3 text-sm font-semibold">{label}</p>
                <p className="mt-0.5 text-[11px] text-slate-400">{category}</p>
              </button>
            ))}
          </div>
        </section>

        <div className="workflow-grid grid gap-5 lg:grid-cols-[1.05fr_.95fr]">
          <section
            id="workflow-panel"
            role="tabpanel"
            aria-labelledby={`tab-${tab}`}
            aria-busy={loading}
            className="panel min-h-[420px] p-5 sm:p-7"
          >
            <div className="mb-6 flex items-start justify-between gap-4">
              <div>
                <p className="eyebrow">{active.label} analysis</p>
                <h2 className="mt-1 font-display text-xl font-bold text-white sm:text-2xl">{active.hint}</h2>
              </div>
              <div aria-hidden="true" className="rounded-xl bg-cyan/10 p-2.5 text-cyan">
                {tab === "multimodal" ? <Sparkles size={20} /> : tab === "text" ? <Type size={20} /> : tab === "audio" ? <Mic2 size={20} /> : <Video size={20} />}
              </div>
            </div>

            {tab === "multimodal" ? (
              <MultimodalInput onSubmit={runMultimodal} loading={loading} />
            ) : tab === "text" ? (
              <TextInput
                onSubmit={(value) => {
                  if (!value.trim()) return setError("Enter some text before analyzing.");
                  void runSingle((signal) => predictText(value, { signal }));
                }}
                loading={loading}
              />
            ) : (
              <FileInput key={tab} kind={tab} onSubmit={(file) => void runSingle((signal) => predictFile(tab, file, { signal }))} loading={loading} />
            )}

            {error && (() => {
              const errInfo = classifyInputError(error);
              return (
                <div
                  role="alert"
                  className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-coral/25 bg-coral/10 p-4 text-sm text-coral"
                >
                  <div className="flex items-start gap-3">
                    <CircleAlert size={18} className="mt-0.5 shrink-0" />
                    <div>
                      <p className="font-semibold text-white">{errInfo.title}</p>
                      <p className="mt-0.5">{error}</p>
                      {errInfo.guidance && (
                        <p className="mt-1 text-xs text-slate-300">{errInfo.guidance}</p>
                      )}
                    </div>
                  </div>
                  {retryAction && (
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => void runGuarded(retryAction)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-coral/40 bg-coral/15 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-coral/25 disabled:opacity-40"
                    >
                      <RefreshCw size={12} />
                      Retry
                    </button>
                  )}
                </div>
              );
            })()}
          </section>

          {tab === "multimodal" ? (
            <MultimodalResultCard prediction={multimodalPrediction} loading={loading} />
          ) : (
            <ResultCard prediction={prediction} loading={loading} />
          )}
        </div>

        <section className="mt-6 grid gap-6 lg:grid-cols-[1fr_1.2fr]">
          <StatusCard status={status} error={statusError} onRefresh={() => void refreshStatus()} />
          <QualityCard prediction={prediction} multimodal={multimodalPrediction} />
        </section>
      </main>

      <footer className="app-footer mx-auto flex max-w-7xl flex-col gap-2 px-6 pb-8 text-xs text-slate-400 sm:flex-row sm:justify-between lg:px-10">
        <span>Emotion Studio · Informational estimates only; not a diagnosis.</span>
        <span>Seven emotion categories</span>
      </footer>
    </div>
  );
}

function MultimodalInput({
  onSubmit,
  loading,
}: {
  onSubmit: (text: string, audioFile: File | null, videoFile: File | null) => void;
  loading: boolean;
}) {
  const [text, setText] = useState("");
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [speechMode, setSpeechMode] = useState<InputMode>("upload");
  const [videoMode, setVideoMode] = useState<InputMode>("upload");
  const [capturingAudio, setCapturingAudio] = useState(false);
  const [capturingVideo, setCapturingVideo] = useState(false);
  const [uploadError, setUploadError] = useState("");

  const capturing = capturingAudio || capturingVideo;
  const canSubmit = Boolean(text.trim() || audioFile || videoFile) && !capturing && !loading;

  const handleSelectAudio = (picked: File | null) => {
    if (!picked) {
      setAudioFile(null);
      return;
    }
    const sizeErr = validateUploadFileSize(picked);
    if (sizeErr) {
      setUploadError(sizeErr);
      setAudioFile(null);
      return;
    }
    setUploadError("");
    setAudioFile(picked);
  };

  const handleSelectVideo = (picked: File | null) => {
    if (!picked) {
      setVideoFile(null);
      return;
    }
    const sizeErr = validateUploadFileSize(picked);
    if (sizeErr) {
      setUploadError(sizeErr);
      setVideoFile(null);
      return;
    }
    setUploadError("");
    setVideoFile(picked);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    onSubmit(text, audioFile, videoFile);
  };

  const handleSpeechModeChange = (next: InputMode) => {
    setSpeechMode(next);
    setAudioFile(null);
    setCapturingAudio(false);
  };

  const handleVideoModeChange = (next: InputMode) => {
    setVideoMode(next);
    setVideoFile(null);
    setCapturingVideo(false);
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      <div>
        <label htmlFor="multimodal-text" className="mb-2 block text-sm font-semibold text-slate-200">
          Conversation text <span className="font-normal text-slate-400">(optional with audio or video)</span>
        </label>
        <textarea
          id="multimodal-text"
          value={text}
          onChange={(e) => setText(e.target.value)}
          maxLength={20000}
          aria-describedby="multimodal-text-count"
          placeholder="Type a message or conversation turn…"
          className="form-control h-28 w-full resize-y rounded-xl border border-slate-200 bg-white p-3.5 text-sm text-slate-900 outline-none transition placeholder:text-slate-500 focus:border-cyan"
        />
        <div className="mt-1 flex justify-end">
          <span id="multimodal-text-count" className="text-xs text-slate-400">{text.length.toLocaleString()} / 20,000 characters</span>
        </div>
      </div>

      <div>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <label className="block text-sm font-semibold text-slate-200">
            Speech audio <span className="font-normal text-slate-400">(optional)</span>
          </label>
          <div className="flex items-center gap-3">
            {speechMode === "upload" && audioFile && (
              <button
                type="button"
                onClick={() => setAudioFile(null)}
                className="flex items-center gap-1 text-xs text-coral hover:underline"
              >
                <X size={13} /> Remove audio
              </button>
            )}
            <SourceSelect
              ariaLabel="Multimodal speech source"
              mode={speechMode}
              onChange={handleSpeechModeChange}
              uploadLabel="Upload WAV file"
              liveLabel="Live microphone"
              compact
            />
          </div>
        </div>

        {speechMode === "upload" ? (
          <label className="input-dropzone flex min-h-24 cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 p-3 text-center transition hover:border-cyan hover:bg-teal-50 focus-within:ring-2 focus-within:ring-cyan focus-within:ring-offset-2 focus-within:ring-offset-white">
            <Volume2 size={20} className="mb-1 text-cyan" />
            <span className="text-sm font-medium text-slate-800">
              {audioFile ? audioFile.name : "Choose a WAV audio file"}
            </span>
            <span className="mt-1 text-xs text-slate-500">WAV · up to 50 MB</span>
            <input
              type="file"
              accept=".wav,audio/wav"
              className="sr-only"
              aria-label="Choose speech audio file"
              onChange={(e) => {
                handleSelectAudio(e.target.files?.[0] ?? null);
                e.currentTarget.value = "";
              }}
            />
          </label>
        ) : (
          <LiveAudioCapture
            compact
            file={audioFile}
            onChange={setAudioFile}
            onCapturingChange={setCapturingAudio}
            disabled={loading}
          />
        )}
      </div>

      <div>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <label className="block text-sm font-semibold text-slate-200">
            Face video <span className="font-normal text-slate-400">(optional)</span>
          </label>
          <div className="flex items-center gap-3">
            {videoMode === "upload" && videoFile && (
              <button
                type="button"
                onClick={() => setVideoFile(null)}
                className="flex items-center gap-1 text-xs text-coral hover:underline"
              >
                <X size={13} /> Remove video
              </button>
            )}
            <SourceSelect
              ariaLabel="Multimodal video source"
              mode={videoMode}
              onChange={handleVideoModeChange}
              uploadLabel="Upload MP4 / WebM"
              liveLabel="Live camera"
              compact
            />
          </div>
        </div>

        {videoMode === "upload" ? (
          <label className="input-dropzone flex min-h-24 cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 p-3 text-center transition hover:border-cyan hover:bg-teal-50 focus-within:ring-2 focus-within:ring-cyan focus-within:ring-offset-2 focus-within:ring-offset-white">
            <Film size={20} className="mb-1 text-cyan" />
            <span className="text-sm font-medium text-slate-800">
              {videoFile ? videoFile.name : "Choose an MP4 or WebM video"}
            </span>
            <span className="mt-1 text-xs text-slate-500">MP4 or WebM · up to 50 MB</span>
            <input
              type="file"
              accept=".mp4,.webm,video/mp4,video/webm"
              className="sr-only"
              aria-label="Choose face video file"
              onChange={(e) => {
                handleSelectVideo(e.target.files?.[0] ?? null);
                e.currentTarget.value = "";
              }}
            />
          </label>
        ) : (
          <LiveVideoCapture
            compact
            file={videoFile}
            onChange={setVideoFile}
            onCapturingChange={setCapturingVideo}
            disabled={loading}
          />
        )}
      </div>

      {uploadError && (
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-coral/25 bg-coral/10 p-3 text-sm text-coral">
          <CircleAlert size={14} className="mt-0.5 shrink-0" />
          <span>{uploadError}</span>
        </div>
      )}

      <div className="pt-2">
        <button
          type="submit"
          disabled={!canSubmit}
          className="primary-button flex w-full items-center justify-center gap-2 rounded-xl bg-cyan px-5 py-3 text-sm font-bold text-ink transition hover:bg-cyan/90 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? <RefreshCw className="animate-spin" size={16} /> : <Sparkles size={16} />}
          {loading ? "Analyzing…" : "Analyze inputs"}
        </button>
      </div>
    </form>
  );
}

function TextInput({ onSubmit, loading }: { onSubmit: (value: string) => void; loading: boolean }) {
  const [value, setValue] = useState("");
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit(value);
      }}
      className="space-y-3"
    >
      <label htmlFor="text-only-input" className="block text-sm font-semibold text-slate-200">
        Conversation text
      </label>
      <textarea
        id="text-only-input"
        value={value}
        onChange={(event) => setValue(event.target.value)}
        maxLength={20000}
        aria-describedby="text-only-count"
        placeholder="Type a message or conversation turn…"
        className="form-control min-h-44 w-full resize-y rounded-xl border border-slate-200 bg-white p-3.5 text-sm text-slate-900 outline-none transition placeholder:text-slate-500 focus:border-cyan"
      />
      <div className="flex flex-wrap items-center justify-between gap-3">
        <span id="text-only-count" className="text-xs text-slate-400">{value.length.toLocaleString()} / 20,000 characters</span>
        <button
          disabled={loading}
          className="primary-button flex items-center gap-2 rounded-xl bg-cyan px-5 py-3 text-sm font-bold text-ink transition hover:bg-cyan/90 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? <RefreshCw className="animate-spin" size={16} /> : <Activity size={16} />} {loading ? "Analyzing…" : "Analyze text"}
        </button>
      </div>
    </form>
  );
}

function FileInput({
  kind,
  onSubmit,
  loading,
}: {
  kind: "audio" | "video";
  onSubmit: (file: File) => void;
  loading: boolean;
}) {
  const [mode, setMode] = useState<InputMode>("upload");
  const [file, setFile] = useState<File | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [uploadError, setUploadError] = useState("");

  const handleModeChange = (next: InputMode) => {
    setMode(next);
    setFile(null);
    setUploadError("");
  };

  const handleSelectFile = (picked: File | null) => {
    if (!picked) {
      setFile(null);
      return;
    }
    const sizeErr = validateUploadFileSize(picked);
    if (sizeErr) {
      setUploadError(sizeErr);
      setFile(null);
      return;
    }
    setUploadError("");
    setFile(picked);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="text-sm font-semibold text-slate-200">
          {kind === "audio" ? "Speech source" : "Face video source"}
        </label>
        <SourceSelect
          ariaLabel={kind === "audio" ? "Speech input source" : "Video input source"}
          mode={mode}
          onChange={handleModeChange}
          uploadLabel={kind === "audio" ? "Upload WAV file" : "Upload MP4 / WebM video"}
          liveLabel={kind === "audio" ? "Record with microphone" : "Record with camera"}
        />
      </div>

      {mode === "upload" ? (
        <label className="input-dropzone flex min-h-52 cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 p-5 text-center transition hover:border-cyan hover:bg-teal-50 focus-within:ring-2 focus-within:ring-cyan focus-within:ring-offset-2 focus-within:ring-offset-white">
          <Upload size={27} className="mb-4 text-cyan" />
          <span className="font-semibold text-slate-800">
            {file ? file.name : `Choose ${kind === "audio" ? "a WAV audio" : "an MP4 or WebM video"} file`}
          </span>
          <span className="mt-2 text-xs text-slate-500">Up to 50 MB · checked before analysis</span>
          <input
            type="file"
            accept={kind === "audio" ? ".wav,audio/wav" : ".mp4,.webm,video/mp4,video/webm"}
            className="sr-only"
            aria-label={`Choose ${kind === "audio" ? "speech audio" : "face video"} file`}
            onChange={(event) => {
              handleSelectFile(event.target.files?.[0] ?? null);
              event.currentTarget.value = "";
            }}
          />
        </label>
      ) : kind === "audio" ? (
        <LiveAudioCapture
          file={file}
          onChange={(nextFile) => {
            setUploadError("");
            setFile(nextFile);
          }}
          onCapturingChange={setCapturing}
          disabled={loading}
        />
      ) : (
        <LiveVideoCapture
          file={file}
          onChange={(nextFile) => {
            setUploadError("");
            setFile(nextFile);
          }}
          onCapturingChange={setCapturing}
          disabled={loading}
        />
      )}

      {uploadError && (
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-coral/25 bg-coral/10 p-3 text-sm text-coral">
          <CircleAlert size={14} className="mt-0.5 shrink-0" />
          <span>{uploadError}</span>
        </div>
      )}

      <div className="flex justify-end">
        <button
          type="button"
          disabled={!file || capturing || loading}
          onClick={() => file && onSubmit(file)}
          className="primary-button flex items-center gap-2 rounded-xl bg-cyan px-5 py-3 text-sm font-bold text-ink transition hover:bg-cyan/90 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? <RefreshCw className="animate-spin" size={16} /> : <Gauge size={16} />} {loading ? "Analyzing…" : `Analyze ${kind === "audio" ? "speech" : "face"}`}
        </button>
      </div>
    </div>
  );
}

const MultimodalResultCard = memo(function MultimodalResultCard({
  prediction,
  loading,
}: {
  prediction: MultimodalPrediction | null;
  loading: boolean;
}) {
  const videoActive = Boolean(
    prediction?.modalities_available.video && (prediction?.modality_weights.video ?? 0) > 0,
  );
  const videoAdvisory = Boolean(
    prediction?.modalities_available.video && (prediction?.modality_weights.video ?? 0) === 0,
  );

  return (
    <section aria-live="polite" className="panel relative overflow-hidden p-6 sm:p-8">
      <div className="absolute -right-20 -top-20 h-48 w-48 rounded-full bg-cyan/10 blur-3xl" />
      <div className="flex items-center justify-between gap-2">
        <p className="eyebrow">Combined result</p>
        {prediction && (
          <span
            className="max-w-[70%] truncate rounded-full bg-cyan/10 px-3 py-1 text-[11px] font-bold text-cyan"
            title={formatFusionMethod(prediction.fusion_method)}
          >
            {formatFusionMethod(prediction.fusion_method)}
          </span>
        )}
      </div>

      {loading ? (
        <div className="flex h-[360px] flex-col items-center justify-center text-slate-400">
          <RefreshCw className="mb-4 animate-spin text-cyan" size={28} />
          <p className="text-sm">Analyzing your inputs…</p>
        </div>
      ) : !prediction ? (
        <div className="flex h-[360px] flex-col items-center justify-center text-center">
          <div className="mb-4 rounded-2xl bg-white/5 p-4 text-slate-400">
            <Sparkles size={27} />
          </div>
          <p className="text-sm text-slate-300">Your combined estimate will appear here.</p>
          <p className="mt-2 text-xs text-slate-400">
            Enter text, optional WAV audio, and/or MP4/WebM face video to analyze
          </p>
        </div>
      ) : (
        <div className="relative mt-6 space-y-6">
          <div>
            <div className="flex items-center justify-between">
              <div>
                <p className="text-xs uppercase tracking-[.2em] text-slate-400">Emotion estimate</p>
                <h2 className="mt-1 font-display text-4xl font-extrabold capitalize text-white sm:text-5xl">
                  {prediction.predicted_emotion}
                </h2>
              </div>
              <div className="text-right">
                <span className="inline-block rounded-full bg-lavender/15 px-3 py-1 text-xs font-bold text-lavender">
                  {(prediction.confidence * 100).toFixed(1)}% confidence
                </span>
                <p className="mt-1 text-xs text-slate-400">{prediction.inference_duration_ms.toFixed(1)} ms total</p>
              </div>
            </div>

            {/* Fusion Rule Banner */}
            {prediction.rule_applied && (
              <div className="mt-4 flex flex-wrap items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs">
                <ShieldCheck size={15} className="shrink-0 text-cyan" />
                <span className="font-semibold text-slate-300">Adjustment:</span>
                <span className="text-cyan">{formatRule(prediction.rule_applied).label}</span>
              </div>
            )}
          </div>

          {/* Probability Bars */}
          <ProbabilityBars probabilities={prediction.probabilities} />

          {/* Modality Status & Weights */}
          <div className="grid grid-cols-1 gap-2 border-t border-white/10 pt-4 text-xs sm:grid-cols-3">
            <div className="rounded-lg bg-ink/60 p-2.5">
              <span className="text-[10px] uppercase text-slate-400">Text</span>
              <p className={`font-semibold ${prediction.modalities_available.text ? "text-white" : "text-slate-400"}`}>
                {prediction.modalities_available.text
                  ? `Active (w: ${prediction.modality_weights.text.toFixed(2)})`
                  : "Excluded"}
              </p>
              {prediction.exclusion_reasons.text && (
                <p className="truncate text-[10px] text-slate-400" title={prediction.exclusion_reasons.text}>
                  {prediction.exclusion_reasons.text}
                </p>
              )}
            </div>
            <div className="rounded-lg bg-ink/60 p-2.5">
              <span className="text-[10px] uppercase text-slate-400">Speech</span>
              {(() => {
                const audioRejected =
                  !prediction.modalities_available.audio &&
                  isSignalRejectionReason(prediction.exclusion_reasons.audio);
                return (
                  <>
                    <p
                      className={`font-semibold ${
                        prediction.modalities_available.audio
                          ? "text-white"
                          : audioRejected
                          ? "text-coral"
                          : "text-slate-400"
                      }`}
                    >
                      {prediction.modalities_available.audio
                        ? `Active (w: ${prediction.modality_weights.audio.toFixed(2)})`
                        : audioRejected
                        ? "Excluded (invalid input)"
                        : "Excluded"}
                    </p>
                    {prediction.exclusion_reasons.audio && (
                      <p
                        className={`truncate text-[10px] ${audioRejected ? "text-coral/90" : "text-slate-400"}`}
                        title={prediction.exclusion_reasons.audio}
                      >
                        {prediction.exclusion_reasons.audio}
                      </p>
                    )}
                  </>
                );
              })()}
            </div>
            <div className="rounded-lg bg-ink/60 p-2.5">
              <span className="text-[10px] uppercase text-slate-400">Face</span>
              {(() => {
                const videoRejected =
                  !prediction.modalities_available.video &&
                  isSignalRejectionReason(prediction.exclusion_reasons.video);
                return (
                  <>
                    <p
                      className={`font-semibold ${
                        videoActive
                          ? "text-white"
                          : videoAdvisory
                          ? "text-amber-300"
                          : videoRejected
                          ? "text-coral"
                          : "text-slate-400"
                      }`}
                    >
                      {videoActive
                        ? `Active (w: ${prediction.modality_weights.video.toFixed(2)})`
                        : videoAdvisory
                        ? "Advisory (w: 0.00)"
                        : videoRejected
                        ? "Excluded (invalid input)"
                        : "Excluded"}
                    </p>
                    {prediction.exclusion_reasons.video && (
                      <p
                        className={`truncate text-[10px] ${videoRejected ? "text-coral/90" : "text-slate-400"}`}
                        title={prediction.exclusion_reasons.video}
                      >
                        {prediction.exclusion_reasons.video}
                      </p>
                    )}
                  </>
                );
              })()}
            </div>
          </div>

          {/* Individual Predictions Breakdown */}
          <div className="border-t border-white/10 pt-4">
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Estimates by input
            </p>
            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
              <div className="rounded-xl border border-white/5 bg-ink/40 p-3">
                <span className="text-[10px] uppercase tracking-wider text-cyan">Text estimate</span>
                <p className="mt-1 font-bold capitalize text-white">
                  {prediction.individual_predictions.text?.predicted_emotion ?? "Not active"}
                </p>
                <p className="text-[10px] text-slate-400">
                  {prediction.individual_predictions.text
                    ? `${(prediction.individual_predictions.text.confidence * 100).toFixed(1)}% conf`
                    : prediction.exclusion_reasons.text ?? "Not provided"}
                </p>
              </div>

              <div className="rounded-xl border border-white/5 bg-ink/40 p-3">
                <span className="text-[10px] uppercase tracking-wider text-coral">Speech estimate</span>
                <p className="mt-1 font-bold capitalize text-white">
                  {prediction.individual_predictions.audio?.predicted_emotion ?? "Not active"}
                </p>
                <p className="text-[10px] text-slate-400">
                  {prediction.individual_predictions.audio
                    ? `${(prediction.individual_predictions.audio.confidence * 100).toFixed(1)}% conf`
                    : prediction.exclusion_reasons.audio ?? "Not provided"}
                </p>
              </div>

              <div className="rounded-xl border border-white/5 bg-ink/40 p-3">
                <span className="text-[10px] uppercase tracking-wider text-lavender">Face estimate</span>
                <p className="mt-1 font-bold capitalize text-white">
                  {prediction.individual_predictions.video?.predicted_emotion ?? "Not active"}
                </p>
                <p className="text-[10px] text-slate-400">
                  {prediction.individual_predictions.video
                    ? `${(prediction.individual_predictions.video.confidence * 100).toFixed(1)}% conf`
                    : prediction.exclusion_reasons.video ?? "Not provided"}
                </p>
              </div>
            </div>
          </div>

          <UncertaintyNotice confidence={prediction.confidence} signalNote={getSignalNote(prediction.quality, "multimodal")} />
        </div>
      )}
    </section>
  );
});

const ResultCard = memo(function ResultCard({ prediction, loading }: { prediction: Prediction | null; loading: boolean }) {
  return (
    <section aria-live="polite" className="panel relative overflow-hidden p-6 sm:p-8">
      <div className="absolute -right-20 -top-20 h-48 w-48 rounded-full bg-lavender/10 blur-3xl" />
      <p className="eyebrow">Result</p>
      {loading ? (
        <div className="flex h-[330px] flex-col items-center justify-center text-slate-400">
          <RefreshCw className="mb-4 animate-spin text-cyan" size={28} />
          <p className="text-sm">Analyzing your input…</p>
        </div>
      ) : !prediction ? (
        <div className="flex h-[330px] flex-col items-center justify-center text-center">
          <div className="mb-4 rounded-2xl bg-white/5 p-4 text-slate-400">
            <Sparkles size={27} />
          </div>
          <p className="text-sm text-slate-300">Your prediction will appear here.</p>
          <p className="mt-2 text-xs text-slate-400">Select a modality to begin</p>
        </div>
      ) : (
        <div className="relative mt-8 space-y-6">
          <div>
            <p className="text-xs uppercase tracking-[.2em] text-slate-400">Predicted emotion</p>
            <h2 className="mt-2 font-display text-5xl font-extrabold capitalize text-white">
              {prediction.predicted_emotion}
            </h2>
            <div className="mt-5 flex items-center gap-3">
              <span className="rounded-full bg-lavender/15 px-3 py-1 text-xs font-bold text-lavender">
                {(prediction.confidence * 100).toFixed(1)}% confidence
              </span>
              <span className="text-xs text-slate-400">{prediction.inference_duration_ms.toFixed(1)} ms</span>
            </div>
          </div>
          <ProbabilityBars probabilities={prediction.probabilities} />
          <UncertaintyNotice confidence={prediction.confidence} signalNote={getSignalNote(prediction.quality, prediction.modality)} />
        </div>
      )}
    </section>
  );
});

const ProbabilityBars = memo(function ProbabilityBars({ probabilities }: { probabilities: Record<Emotion, number> }) {
  return (
    <div className="mt-6 space-y-2.5">
      {Object.entries(probabilities).map(([label, value]) => (
        <div key={label} className="flex items-center gap-3 text-xs">
          <span className="w-16 capitalize text-slate-400">{label}</span>
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/10">
            <div className={`h-full rounded-full ${barColors[label as Emotion]}`} style={{ width: `${value * 100}%` }} />
          </div>
          <span className="w-12 text-right font-semibold text-slate-300">{formatProbabilityPercent(value)}</span>
        </div>
      ))}
    </div>
  );
});

const StatusCard = memo(function StatusCard({
  status,
  error,
  onRefresh,
}: {
  status: ModelsStatus | null;
  error: string;
  onRefresh: () => void;
}) {
  return (
    <section className="panel p-5 sm:p-6">
      <div className="flex items-center justify-between">
        <div>
          <p className="eyebrow">Connection</p>
          <h2 className="mt-1 font-display text-xl font-bold text-white">Service status</h2>
        </div>
        <button type="button" onClick={onRefresh} aria-label="Refresh service status" className="rounded-lg p-2 text-slate-400 hover:bg-white/10 hover:text-cyan">
          <RefreshCw size={17} />
        </button>
      </div>
      {error ? (
        <p role="status" className="mt-7 text-sm text-coral">Couldn’t load service status. Try refreshing.</p>
      ) : (
        <div className="mt-6 space-y-3">
          {(["text", "audio", "video"] as const).map((name) => {
            const model = status?.models[name];
            return (
              <div key={name} className="flex items-center justify-between rounded-xl bg-ink/60 px-4 py-3">
                <div className="flex items-center gap-3">
                  <span className={`flex h-7 w-7 items-center justify-center rounded-lg ${model?.loaded ? "bg-cyan/10 text-cyan" : "bg-white/5 text-slate-400"}`}>
                    {model?.loaded ? <Check size={15} /> : <CircleAlert size={15} />}
                  </span>
                  <span className="text-sm font-medium capitalize text-slate-300">
                    {name === "audio" ? "Speech" : name === "video" ? "Face" : "Text"}
                  </span>
                </div>
                      <span className="text-xs text-slate-400">{model?.loaded ? "Ready" : "Unavailable"}</span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
});

const QualityCard = memo(function QualityCard({
  prediction,
  multimodal,
}: {
  prediction: Prediction | null;
  multimodal: MultimodalPrediction | null;
}) {
  const quality = useMemo(() => {
    if (multimodal?.quality) return multimodal.quality;
    return prediction?.quality ?? {};
  }, [prediction, multimodal]);

  return (
    <section className="panel p-6">
      <p className="eyebrow">Signal quality</p>
      <h2 className="mt-2 font-display text-xl font-bold text-white">Reliability context</h2>
      {!prediction && !multimodal ? (
        <p className="muted mt-6">Quality and acoustic reliability details become available after prediction.</p>
      ) : (
        <div className="mt-6 grid grid-cols-2 gap-3">
          {Object.entries(quality).length ? (
            Object.entries(quality).map(([key, value]) => (
              <div key={key} className="rounded-xl bg-ink/60 p-4">
                <p className="text-[10px] uppercase tracking-wider text-slate-400">{qualityLabel(key)}</p>
                <p className="mt-2 text-lg font-bold text-white">
                  {value === null || value === undefined
                    ? "N/A"
                    : key.includes("coverage")
                    ? `${(value * 100).toFixed(1)}%`
                    : key.endsWith("_rms_db")
                    ? `${Number(value).toFixed(1)} dB`
                    : key.endsWith("_db")
                    ? `${Number(value).toFixed(1)} dB`
                    : key.endsWith("_s")
                    ? `${Number(value).toFixed(2)} s`
                    : key.includes("has_insufficient_speech")
                    ? Number(value) >= 0.5
                      ? "Insufficient"
                      : "Sufficient"
                    : key.includes("low_volume_warning")
                    ? Number(value) >= 0.5
                      ? "Low (< -40 dB)"
                      : "Normal"
                    : key.includes("quality_score") || key.endsWith("_ratio") || key.endsWith("_confidence")
                    ? `${(Number(value) * 100).toFixed(1)}%`
                    : Number(value).toFixed(3)}
                </p>
              </div>
            ))
          ) : (
            <p className="col-span-2 text-sm text-slate-400">No modality-specific quality fields were returned.</p>
          )}
        </div>
      )}
    </section>
  );
});

export default App;
