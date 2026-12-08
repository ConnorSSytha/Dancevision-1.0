import { Check, Scissors, Undo2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Badge, Button, Input, cn } from "@/components/ui";
import type { VideoPlayerHandle } from "@/components/video/VideoPlayer";
import { useUpdateVideo } from "@/hooks/queries";
import { formatTime } from "@/lib/format";
import { MIN_TRIM_LENGTH_S, effectiveRange, hasTrim, moveHandle, snapToFrame, trimUpdate, validateTrim, type TimeRangeS } from "@/lib/trim";
import { errorMessage } from "@/services/http";
import type { Video } from "@/types/api";

/** Subscribe to a player's clock (throttled to ~15 Hz for UI). */
export function usePlayerTime(player: React.RefObject<VideoPlayerHandle | null>): number {
  const [t, setT] = useState(0);
  useEffect(() => {
    let off: (() => void) | undefined;
    let last = 0;
    let latest = 0;
    let trailing = 0;
    const attach = () => {
      const src = player.current?.timeSource;
      if (!src) return false;
      setT(src.getTime());
      off = src.subscribe((time) => {
        latest = time;
        const now = performance.now();
        if (now - last > 66) {
          last = now;
          setT(time);
        } else if (!trailing) {
          // Never drop the last update of a burst (e.g. a seek while paused): apply it at the end
          // of the throttle window.
          trailing = window.setTimeout(() => {
            trailing = 0;
            last = performance.now();
            setT(latest);
          }, 66 - (now - last));
        }
      });
      return true;
    };
    if (!attach()) {
      const id = window.setInterval(() => attach() && window.clearInterval(id), 100);
      return () => {
        window.clearInterval(id);
        window.clearTimeout(trailing);
        off?.();
      };
    }
    return () => {
      window.clearTimeout(trailing);
      off?.();
    };
  }, [player]);
  return t;
}

export function TrimEditor({
  video,
  player,
  onRangeChange,
}: {
  video: Video;
  player: React.RefObject<VideoPlayerHandle | null>;
  /** Reports the (unsaved) range while editing, e.g. to loop-preview it. */
  onRangeChange?: (r: TimeRangeS) => void;
}) {
  const duration = video.duration_s ?? 0;
  const fps = video.fps;
  // Keyed on the saved VALUES, not the video object: saving something else (e.g. the dancer box)
  // returns a new video object and must not throw away trim edits that are not saved yet.
  const { start: savedStart, end: savedEnd } = effectiveRange(video);
  const saved = useMemo<TimeRangeS>(() => ({ start: savedStart, end: savedEnd }), [savedStart, savedEnd]);
  const [range, setRange] = useState<TimeRangeS>(saved);
  const [startText, setStartText] = useState(saved.start.toFixed(2));
  const [endText, setEndText] = useState(saved.end.toFixed(2));
  const update = useUpdateVideo(video.id);
  const bar = useRef<HTMLDivElement>(null);
  const dragging = useRef<"start" | "end" | null>(null);
  const now = usePlayerTime(player);

  // Re-sync when the saved trim changes (e.g. after save or from another tab).
  useEffect(() => {
    setRange(saved);
    setStartText(saved.start.toFixed(2));
    setEndText(saved.end.toFixed(2));
  }, [saved]);
  useEffect(() => onRangeChange?.(range), [range, onRangeChange]);

  const apply = (r: TimeRangeS) => {
    setRange(r);
    setStartText(r.start.toFixed(2));
    setEndText(r.end.toFixed(2));
  };
  const bounds = { start: 0, end: duration };
  const error = validateTrim(range.start, range.end, duration);
  const dirty = Math.abs(range.start - saved.start) > 1e-3 || Math.abs(range.end - saved.end) > 1e-3;
  const pct = (t: number) => `${duration > 0 ? (t / duration) * 100 : 0}%`;

  const timeAtPointer = (clientX: number) => {
    const box = bar.current!.getBoundingClientRect();
    return snapToFrame(((clientX - box.left) / box.width) * duration, fps, duration);
  };

  const onPointerDown = (which: "start" | "end") => (e: React.PointerEvent) => {
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragging.current = which;
  };
  const onPointerMove = (e: React.PointerEvent) => {
    if (!dragging.current) return;
    const t = timeAtPointer(e.clientX);
    apply(moveHandle(range, dragging.current, t, bounds));
    player.current?.seek(t);
  };
  const onPointerUp = () => {
    dragging.current = null;
  };

  const setFromPlayhead = (which: "start" | "end") => {
    const t = snapToFrame(player.current?.getTime() ?? 0, fps, duration);
    apply(moveHandle(range, which, t, bounds));
  };

  const commitText = (which: "start" | "end", text: string) => {
    const v = Number(text);
    if (!Number.isFinite(v)) {
      apply(range);
      return;
    }
    // Typed times are kept as typed (clamped); only drags / playhead edits snap to frames.
    const t = Math.min(duration, Math.max(0, v));
    apply(which === "start" ? { ...range, start: t } : { ...range, end: t });
  };

  return (
    <div className="space-y-3" data-testid="trim-editor">
      <div className="flex items-center justify-between gap-2">
        <p className="flex items-center gap-2 text-xs font-semibold tracking-wider text-faint uppercase">
          <Scissors className="size-3.5" /> Trim
          {hasTrim(video) ? <Badge tone="ok">saved</Badge> : <Badge>full video</Badge>}
        </p>
        <span className="tabular text-xs text-muted">
          {formatTime(range.start)} – {formatTime(range.end)} · {(range.end - range.start).toFixed(2)} s
        </span>
      </div>
      <div
        ref={bar}
        className="relative h-9 cursor-pointer rounded-lg bg-surface-3"
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onClick={(e) => player.current?.seek(timeAtPointer(e.clientX))}
        data-testid="trim-bar"
      >
        <div className="absolute inset-y-0 rounded-lg bg-accent/25" style={{ left: pct(range.start), width: `calc(${pct(range.end)} - ${pct(range.start)})` }} />
        <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-text/80" style={{ left: pct(now) }} />
        {(["start", "end"] as const).map((which) => (
          <div
            key={which}
            role="slider"
            aria-label={`Trim ${which}`}
            aria-valuemin={0}
            aria-valuemax={duration}
            aria-valuenow={range[which]}
            tabIndex={0}
            onPointerDown={onPointerDown(which)}
            onClick={(e) => e.stopPropagation()}
            onKeyDown={(e) => {
              const step = (fps ? 1 / fps : 1 / 30) * (e.shiftKey ? 10 : 1);
              if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                e.preventDefault();
                apply(moveHandle(range, which, range[which] + (e.key === "ArrowRight" ? step : -step), bounds));
              }
            }}
            className={cn(
              "absolute top-0 bottom-0 z-10 flex w-3 -translate-x-1/2 cursor-ew-resize items-center justify-center rounded bg-accent shadow",
            )}
            style={{ left: pct(range[which]) }}
          >
            <span className="h-4 w-0.5 rounded bg-on-accent/80" />
          </div>
        ))}
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <label className="w-28">
          <span className="mb-1 block text-[11px] text-faint">Start (s)</span>
          <Input
            aria-label="Trim start seconds"
            value={startText}
            inputMode="decimal"
            onChange={(e) => setStartText(e.target.value)}
            onBlur={() => commitText("start", startText)}
            onKeyDown={(e) => e.key === "Enter" && commitText("start", startText)}
          />
        </label>
        <label className="w-28">
          <span className="mb-1 block text-[11px] text-faint">End (s)</span>
          <Input
            aria-label="Trim end seconds"
            value={endText}
            inputMode="decimal"
            onChange={(e) => setEndText(e.target.value)}
            onBlur={() => commitText("end", endText)}
            onKeyDown={(e) => e.key === "Enter" && commitText("end", endText)}
          />
        </label>
        <Button size="sm" variant="secondary" onClick={() => setFromPlayhead("start")}>
          Start at playhead
        </Button>
        <Button size="sm" variant="secondary" onClick={() => setFromPlayhead("end")}>
          End at playhead
        </Button>
        <div className="ml-auto flex gap-2">
          {hasTrim(video) && (
            <Button
              size="sm"
              variant="ghost"
              icon={<Undo2 className="size-3.5" />}
              onClick={() => update.mutate({ clear_trim: true })}
              loading={update.isPending && !dirty}
            >
              Use full video
            </Button>
          )}
          <Button
            size="sm"
            variant="primary"
            icon={<Check className="size-3.5" />}
            disabled={!dirty || !!error}
            loading={update.isPending && dirty}
            onClick={() => update.mutate(trimUpdate(range.start, range.end, duration, fps))}
          >
            Save trim
          </Button>
        </div>
      </div>
      {error && dirty && <p className="text-xs text-warn">{error}</p>}
      {update.isError && <p className="text-xs text-bad">{errorMessage(update.error)}</p>}
      <p className="text-[11px] text-faint">
        Drag the handles, type times, or use the playhead. Minimum length {MIN_TRIM_LENGTH_S} s. Only the trimmed range is analyzed.
      </p>
    </div>
  );
}
