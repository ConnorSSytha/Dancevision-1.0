/**
 * Frame-aware video player used everywhere (workspace, practice, comparison).
 *
 * - Exposes an imperative handle (play/pause/seek/stepFrame/setRate/getTime/video element).
 * - Publishes a high-frequency time source (requestVideoFrameCallback when available, else rAF)
 *   through VideoOverlayContext so overlays (PoseOverlay, MaskOverlay, custom canvases) redraw on
 *   every presented frame and align to the *displayed content box* (object-fit: contain letterbox).
 * - Mirroring flips video + overlays together (CSS transform on the shared stage).
 * - Optional loop range [start, end] (seconds) for practice loops.
 */
import { Pause, Play, Repeat, SkipBack, SkipForward, FlipHorizontal2 } from "lucide-react";
import {
  createContext,
  forwardRef,
  useCallback,
  useContext,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { IconButton, Select, cn } from "@/components/ui";
import { formatTime } from "@/lib/format";

export interface TimeSource {
  getTime: () => number;
  subscribe: (cb: (t: number) => void) => () => void;
}

export interface ContentRect {
  /** Displayed video content box inside the stage, in CSS px. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** Intrinsic video size (working-video pixels). */
  videoWidth: number;
  videoHeight: number;
}

export interface VideoOverlayContextValue {
  time: TimeSource;
  rect: ContentRect | null;
  mirrored: boolean;
}

export const VideoOverlayContext = createContext<VideoOverlayContextValue | null>(null);

export function useVideoOverlay(): VideoOverlayContextValue {
  const ctx = useContext(VideoOverlayContext);
  if (!ctx) throw new Error("useVideoOverlay must be used inside <VideoPlayer>");
  return ctx;
}

/** Map working-video pixel coords to stage CSS px. */
export function videoToStage(rect: ContentRect, x: number, y: number): [number, number] {
  return [rect.x + (x / rect.videoWidth) * rect.width, rect.y + (y / rect.videoHeight) * rect.height];
}

/** Map stage CSS px (e.g. a click) to working-video pixels; accounts for mirroring. */
export function stageToVideo(rect: ContentRect, sx: number, sy: number, mirrored: boolean, stageWidth: number): [number, number] {
  const x = mirrored ? stageWidth - sx : sx;
  return [((x - rect.x) / rect.width) * rect.videoWidth, ((sy - rect.y) / rect.height) * rect.videoHeight];
}

export interface VideoPlayerHandle {
  video: HTMLVideoElement | null;
  play: () => Promise<void>;
  pause: () => void;
  toggle: () => void;
  seek: (t: number) => void;
  stepFrame: (n: number) => void;
  setRate: (r: number) => void;
  getTime: () => number;
  timeSource: TimeSource;
}

export interface VideoPlayerProps {
  src: string;
  fps?: number | null;
  mirrored?: boolean;
  onMirroredChange?: (m: boolean) => void;
  rate?: number;
  onRateChange?: (r: number) => void;
  loop?: { start: number; end: number } | null;
  loopEnabled?: boolean;
  onLoopEnabledChange?: (v: boolean) => void;
  /** Called on every presented frame (throttle in the consumer if doing heavy work). */
  onTime?: (t: number) => void;
  onPlayingChange?: (playing: boolean) => void;
  onLoadedMetadata?: (v: HTMLVideoElement) => void;
  controls?: boolean;
  muted?: boolean;
  className?: string;
  stageClassName?: string;
  /** Rendered absolutely over the video stage (inside the mirror transform). */
  children?: ReactNode;
  /** Rendered over the stage but NOT mirrored (e.g. text badges). */
  hud?: ReactNode;
  /** Extra controls appended to the control bar. */
  extraControls?: ReactNode;
  onStageClick?: (videoXY: [number, number], ev: React.MouseEvent) => void;
  /** data-testid of the player root. */
  testId?: string;
}

export const PLAYBACK_RATES = [0.25, 0.5, 0.75, 1, 1.25, 1.5];

export const VideoPlayer = forwardRef<VideoPlayerHandle, VideoPlayerProps>(function VideoPlayer(
  {
    src,
    fps,
    mirrored = false,
    onMirroredChange,
    rate = 1,
    onRateChange,
    loop,
    loopEnabled = false,
    onLoopEnabledChange,
    onTime,
    onPlayingChange,
    onLoadedMetadata,
    controls = true,
    muted,
    className,
    stageClassName,
    children,
    hud,
    extraControls,
    onStageClick,
    testId,
  },
  ref,
) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const subscribers = useRef(new Set<(t: number) => void>());
  const [rect, setRect] = useState<ContentRect | null>(null);
  const [playing, setPlaying] = useState(false);
  const [displayTime, setDisplayTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const loopRef = useRef({ loop, loopEnabled });
  loopRef.current = { loop, loopEnabled };
  const onTimeRef = useRef(onTime);
  onTimeRef.current = onTime;
  const frameDur = 1 / (fps && fps > 0 ? fps : 30);

  const emit = useCallback((t: number) => {
    const { loop: lp, loopEnabled: le } = loopRef.current;
    const v = videoRef.current;
    if (v && le && lp && lp.end > lp.start && !v.paused && t >= lp.end - frameDur / 2) {
      v.currentTime = lp.start;
      t = lp.start;
    }
    for (const cb of subscribers.current) cb(t);
    onTimeRef.current?.(t);
  }, [frameDur]);

  const timeSource = useMemo<TimeSource>(
    () => ({
      getTime: () => videoRef.current?.currentTime ?? 0,
      subscribe: (cb) => {
        subscribers.current.add(cb);
        return () => subscribers.current.delete(cb);
      },
    }),
    [],
  );

  // Frame clock: rVFC gives the exact media time of each presented frame.
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    let handle = 0;
    let raf = 0;
    let stopped = false;
    const hasRvfc = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
    const onFrame = (_now: number, meta?: VideoFrameCallbackMetadata) => {
      if (stopped) return;
      emit(meta?.mediaTime ?? v.currentTime);
      if (hasRvfc) handle = v.requestVideoFrameCallback(onFrame);
    };
    const tick = () => {
      if (stopped) return;
      if (!v.paused) emit(v.currentTime);
      raf = requestAnimationFrame(tick);
    };
    if (hasRvfc) handle = v.requestVideoFrameCallback(onFrame);
    else raf = requestAnimationFrame(tick);
    const onSeeked = () => emit(v.currentTime);
    v.addEventListener("seeked", onSeeked);
    return () => {
      stopped = true;
      if (hasRvfc && handle) v.cancelVideoFrameCallback(handle);
      if (raf) cancelAnimationFrame(raf);
      v.removeEventListener("seeked", onSeeked);
    };
  }, [emit, src]);

  // Throttled UI clock for the time readout.
  useEffect(() => {
    let last = 0;
    let latest = 0;
    let trailing = 0;
    const off = timeSource.subscribe((t) => {
      latest = t;
      const now = performance.now();
      if (now - last > 66) {
        last = now;
        setDisplayTime(t);
      } else if (!trailing) {
        trailing = window.setTimeout(() => {
          trailing = 0;
          last = performance.now();
          setDisplayTime(latest);
        }, 66 - (now - last));
      }
    });
    return () => {
      window.clearTimeout(trailing);
      off();
    };
  }, [timeSource]);

  useEffect(() => {
    const v = videoRef.current;
    if (v) v.playbackRate = rate;
  }, [rate]);

  // Content rect (object-fit: contain).
  const measure = useCallback(() => {
    const v = videoRef.current;
    const stage = stageRef.current;
    if (!v || !stage || !v.videoWidth) return;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    const scale = Math.min(sw / v.videoWidth, sh / v.videoHeight);
    const w = v.videoWidth * scale;
    const h = v.videoHeight * scale;
    setRect({ x: (sw - w) / 2, y: (sh - h) / 2, width: w, height: h, videoWidth: v.videoWidth, videoHeight: v.videoHeight });
  }, []);

  useLayoutEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const ro = new ResizeObserver(measure);
    ro.observe(stage);
    return () => ro.disconnect();
  }, [measure]);

  /** Show frame i (seek to its middle, so the decoder never lands on the previous frame). */
  const seekFrame = useCallback(
    (i: number) => {
      const v = videoRef.current;
      if (!v) return;
      const max = Number.isFinite(v.duration) ? v.duration : Infinity;
      v.currentTime = Math.max(0, Math.min(max - 1e-3, (Math.max(0, i) + 0.5) * frameDur));
    },
    [frameDur],
  );

  const seek = useCallback(
    (t: number) => {
      const v = videoRef.current;
      if (!v) return;
      // The frame on screen at time t (frame i is displayed from i/fps; same rule as the overlays).
      if (fps) seekFrame(Math.floor(t * fps + 1e-3));
      else v.currentTime = Math.max(0, Math.min(Number.isFinite(v.duration) ? v.duration - 1e-3 : t, t));
    },
    [fps, seekFrame],
  );

  const stepFrame = useCallback(
    (n: number) => {
      const v = videoRef.current;
      if (!v) return;
      v.pause();
      if (fps) seekFrame(Math.floor(v.currentTime * fps + 1e-3) + n);
      else v.currentTime = Math.max(0, v.currentTime + n * frameDur);
    },
    [fps, seekFrame, frameDur],
  );

  useImperativeHandle(
    ref,
    () => ({
      get video() {
        return videoRef.current;
      },
      play: async () => {
        await videoRef.current?.play();
      },
      pause: () => videoRef.current?.pause(),
      toggle: () => {
        const v = videoRef.current;
        if (!v) return;
        if (v.paused) void v.play();
        else v.pause();
      },
      seek,
      stepFrame,
      setRate: (r: number) => {
        if (videoRef.current) videoRef.current.playbackRate = r;
      },
      getTime: () => videoRef.current?.currentTime ?? 0,
      timeSource,
    }),
    [seek, stepFrame, timeSource],
  );

  const ctx = useMemo<VideoOverlayContextValue>(() => ({ time: timeSource, rect, mirrored }), [timeSource, rect, mirrored]);

  const handleStageClick = (ev: React.MouseEvent<HTMLDivElement>) => {
    if (!onStageClick || !rect || !stageRef.current) return;
    const box = stageRef.current.getBoundingClientRect();
    const sx = ev.clientX - box.left;
    const sy = ev.clientY - box.top;
    onStageClick(stageToVideo(rect, sx, sy, mirrored, box.width), ev);
  };

  const frameNo = fps ? Math.floor(displayTime * fps + 1e-6) : null;

  return (
    <div
      className={cn("flex flex-col overflow-hidden rounded-xl border border-border bg-black", className)}
      data-testid={testId}
      data-mirrored={mirrored ? "true" : "false"}
    >
      {/* The stage owns the video area; controls sit below it and never cover the image. */}
      <div ref={stageRef} data-testid="video-stage" className={cn("relative min-h-0 bg-black", stageClassName ?? "flex-1")} onClick={handleStageClick}>
        <div className="absolute inset-0" style={mirrored ? { transform: "scaleX(-1)" } : undefined}>
          <video
            ref={videoRef}
            src={src}
            className="absolute inset-0 h-full w-full object-contain"
            playsInline
            preload="auto"
            muted={muted}
            onLoadedMetadata={(e) => {
              setDuration(e.currentTarget.duration);
              measure();
              onLoadedMetadata?.(e.currentTarget);
            }}
            onPlay={() => {
              setPlaying(true);
              onPlayingChange?.(true);
            }}
            onPause={() => {
              setPlaying(false);
              onPlayingChange?.(false);
            }}
            onEnded={() => {
              const { loop: lp, loopEnabled: le } = loopRef.current;
              if (le && lp) {
                seek(lp.start);
                void videoRef.current?.play();
              }
            }}
          />
          <VideoOverlayContext.Provider value={ctx}>
            <div className="pointer-events-none absolute inset-0">{children}</div>
          </VideoOverlayContext.Provider>
        </div>
        {hud && <div className="pointer-events-none absolute inset-0">{hud}</div>}
      </div>
      {controls && (
        <div className="flex items-center gap-1 border-t border-border bg-surface px-2 py-1.5">
          <IconButton label="Previous frame (,)" icon={<SkipBack className="size-4" />} onClick={() => stepFrame(-1)} />
          <IconButton
            label={playing ? "Pause (space)" : "Play (space)"}
            icon={playing ? <Pause className="size-4" /> : <Play className="size-4" />}
            onClick={() => {
              const v = videoRef.current;
              if (!v) return;
              if (v.paused) void v.play();
              else v.pause();
            }}
          />
          <IconButton label="Next frame (.)" icon={<SkipForward className="size-4" />} onClick={() => stepFrame(1)} />
          <span className="tabular ml-1 min-w-0 truncate text-xs text-muted">
            {formatTime(displayTime)} / {formatTime(duration)}
            {frameNo !== null && <span className="ml-2 text-faint">frame {frameNo}</span>}
          </span>
          <div className="ml-auto flex shrink-0 items-center gap-1">
            {extraControls}
            {onLoopEnabledChange && (
              <IconButton
                label={loopEnabled ? "Loop on" : "Loop off"}
                className={cn(loopEnabled && "text-accent")}
                icon={<Repeat className="size-4" />}
                onClick={() => onLoopEnabledChange(!loopEnabled)}
              />
            )}
            {onMirroredChange && (
              <IconButton
                label={mirrored ? "Mirrored" : "Mirror"}
                className={cn(mirrored && "text-accent")}
                icon={<FlipHorizontal2 className="size-4" />}
                onClick={() => onMirroredChange(!mirrored)}
              />
            )}
            {onRateChange && (
              <div className="w-20 shrink-0">
                <Select className="h-7 text-xs" value={rate} onChange={(e) => onRateChange(Number(e.target.value))} aria-label="Playback speed">
                  {PLAYBACK_RATES.map((r) => (
                    <option key={r} value={r}>
                      {r}×
                    </option>
                  ))}
                </Select>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
});

/**
 * Keyboard shortcuts for a player: space = play/pause, , / . = frame step, ← / → = ±1 s.
 * Ignored while typing in inputs.
 */
export function usePlayerShortcuts(player: React.RefObject<VideoPlayerHandle | null>, enabled = true): void {
  useEffect(() => {
    if (!enabled) return;
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable)) return;
      const p = player.current;
      if (!p) return;
      if (e.key === " ") {
        if (el?.closest('button, [role="button"], a[href]')) return;
        e.preventDefault();
        p.toggle();
      } else if (e.key === ",") p.stepFrame(-1);
      else if (e.key === ".") p.stepFrame(1);
      else if (e.key === "ArrowLeft") p.seek(p.getTime() - 1);
      else if (e.key === "ArrowRight") p.seek(p.getTime() + 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [player, enabled]);
}
