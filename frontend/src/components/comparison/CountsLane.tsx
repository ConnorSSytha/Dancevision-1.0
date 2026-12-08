/**
 * 8-count sections and choreography markers on the shared timeline (reference time, same horizontal
 * scale as <Timeline>). Beats come from the reference audio when they are reliable; Count 1 and a
 * second beat marker can be placed or dragged to set (or correct) the beat spacing; custom markers
 * can be added, moved and renamed. Everything is saved with the comparison. Clicking a section seeks
 * both clips to its start (via the confirmed music mapping when there is one); the section panel
 * loops it and lists the reliable findings inside it.
 */
import { Flag, Music, Plus, Repeat, Trash2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Badge, Button, IconButton, cn } from "@/components/ui";
import { useComparisonBeats, usePractice, useSavePractice } from "@/hooks/queries";
import { beatGrid, beatsBetween, countSections, nearestIndex, sectionAt, type CountsInput, type CountSection } from "@/lib/counts";
import { formatTime } from "@/lib/format";
import { displayedFrame } from "@/lib/pose";
import type { ChoreoMarker, ComparisonResult, Finding } from "@/types/api";

interface Draft extends CountsInput {
  markers: ChoreoMarker[];
}

const newId = () => Math.random().toString(36).slice(2, 10);

export function CountsLane({
  comparisonId,
  result,
  time,
  refFps,
  musicConfirmed,
  loop,
  onSeekSection,
  onLoopSection,
  onReplayFinding,
}: {
  comparisonId: string;
  result: ComparisonResult;
  /** Reference playhead (s). */
  time: number;
  refFps: number;
  /** The music mapping is confirmed or independently reliable (timing available). */
  musicConfirmed: boolean;
  loop?: { start: number; end: number };
  onSeekSection: (start: number) => void;
  onLoopSection: (start: number, end: number) => void;
  onReplayFinding: (f: Finding) => void;
}) {
  const beatsQ = useComparisonBeats(comparisonId);
  const practiceQ = usePractice(comparisonId);
  const save = useSavePractice(comparisonId);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const lane = useRef<HTMLDivElement>(null);
  const times = result.series.times_s;
  const t0 = times[0] ?? 0;
  const t1 = times.at(-1) ?? 1;
  const span = Math.max(1e-6, t1 - t0);
  const pos = (t: number) => `${((Math.min(t1, Math.max(t0, t)) - t0) / span) * 100}%`;
  const reliableBeats = beatsQ.data?.reliable ? beatsQ.data.beats_s : null;
  const waveform = beatsQ.data?.waveform;
  const waveformPath = useMemo(() => {
    if (!waveform?.peaks.length) return "";
    const gain = 8 / Math.max(0.04, ...waveform.peaks);
    const step = (waveform.end_s - waveform.start_s) / waveform.peaks.length;
    return waveform.peaks.map((peak, index) => {
      const t = waveform.start_s + step * (index + 0.5);
      const x = (((t - t0) / span) * 1000).toFixed(2);
      const height = Math.max(0.3, peak * gain);
      return `M${x} ${(9 - height).toFixed(2)}V${(9 + height).toFixed(2)}`;
    }).join(" ");
  }, [waveform, t0, span]);

  // Load the saved layout once; afterwards local edits are the source of truth (saved debounced).
  useEffect(() => {
    if (draft || !practiceQ.data) return;
    const p = practiceQ.data;
    setDraft({ count1_s: p.count1_s ?? null, spacing_marker_s: p.spacing_marker_s ?? null, spacing_beats: p.spacing_beats ?? null, beat_source: p.beat_source ?? "audio", markers: p.markers ?? [] });
  }, [practiceQ.data, draft]);
  const dirty = useRef(false);
  useEffect(() => {
    if (!draft || !dirty.current) return;
    const id = window.setTimeout(() => {
      dirty.current = false;
      save.mutate({ ...draft, updated_at: null });
    }, 350);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft]);
  const edit = (f: (d: Draft) => Draft) => {
    dirty.current = true;
    setDraft((d) => (d ? f(d) : d));
  };

  /** Count 1 is stored exactly as shown: snapped to the nearest suggested beat when audio beats are used. */
  const placeCount1 = (t: number, d: Draft) => {
    const snap = d.beat_source === "audio" && reliableBeats && reliableBeats.length >= 4 ? reliableBeats[nearestIndex(reliableBeats, t)] : t;
    return Math.round(snap * 1000) / 1000;
  };
  const grid = useMemo(() => (draft ? beatGrid(draft, reliableBeats, t0, t1) : null), [draft, reliableBeats, t0, t1]);
  const sections = useMemo(() => (grid ? countSections(grid, t1) : []), [grid, t1]);
  // The player seeks to the displayed video frame. A beat inside that frame can
  // be slightly later than its timestamp, so use the same frame rule for selection.
  const fps = refFps > 0 ? refFps : 30;
  const frame = displayedFrame(time, fps);
  const active = sectionAt(sections, (frame + 0.999) / fps);
  const activeBeat = active?.beats.findLastIndex((beat) => beat < active.end && displayedFrame(beat, fps) <= frame) ?? -1;
  const sel: CountSection | null = selected !== null ? (sections[selected] ?? null) : null;
  const sectionFindings = sel
    ? result.findings.filter((f) => !f.suppressed && f.confidence >= 0.7 && f.ref_start_s < sel.end && f.ref_end_s > sel.start)
    : [];

  const timeAt = (clientX: number) => {
    const r = lane.current?.getBoundingClientRect();
    if (!r) return t0;
    return t0 + Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * span;
  };
  /** Pointer-drag a flag; `apply` receives the time under the pointer. */
  const drag = (apply: (t: number) => void) => (e: React.PointerEvent) => {
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => apply(timeAt(ev.clientX));
    const up = (ev: PointerEvent) => {
      apply(timeAt(ev.clientX));
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  if (!draft) return null;
  const source = grid?.source;
  const bpm = grid ? Math.round(60 / grid.period) : null;
  return (
    <div className="min-w-0 space-y-3" data-testid="counts-lane">
      <div className="flex flex-wrap items-center gap-1.5 text-xs">
        <Music className="size-3.5 text-accent" />
        <span className="mr-2 text-sm font-semibold">8-counts</span>
        <Button size="xs" variant="secondary" onClick={() => edit((d) => ({ ...d, count1_s: placeCount1(time, d) }))} data-testid="set-count1">
          Count 1 here
        </Button>
        <Button
          size="xs"
          variant="ghost"
          disabled={grid?.count1 === null || grid?.count1 === undefined}
          title="Mark a later beat (any beat) to set the beat spacing"
          onClick={() =>
            edit((d) => {
              const c1 = grid?.count1 ?? d.count1_s;
              const t = Math.round(time * 1000) / 1000;
              return { ...d, beat_source: "manual", count1_s: c1, spacing_marker_s: t, spacing_beats: c1 !== null && grid ? beatsBetween(c1, t, grid.period) : null };
            })
          }
          data-testid="set-second-beat"
        >
          Second beat here
        </Button>
        {reliableBeats && (
          <Button
            size="xs"
            variant={draft.beat_source === "audio" ? "subtle" : "ghost"}
            onClick={() =>
              edit((d) => ({
                ...d,
                beat_source: d.beat_source === "audio" ? "manual" : "audio",
                spacing_marker_s: d.beat_source === "audio" ? d.spacing_marker_s : null,
                spacing_beats: d.beat_source === "audio" ? d.spacing_beats : null,
              }))
            }
            data-testid="use-audio-beats"
            aria-pressed={draft.beat_source === "audio"}
          >
            Audio beats {draft.beat_source === "audio" ? "on" : "off"}
          </Button>
        )}
        <Button
          size="xs"
          variant="ghost"
          icon={<Plus className="size-3.5" />}
          onClick={() => edit((d) => ({ ...d, markers: [...d.markers, { id: newId(), time_s: Math.round(time * 1000) / 1000, label: `Marker ${d.markers.length + 1}` }] }))}
          data-testid="add-marker"
        >
          Marker
        </Button>
        <span className="basis-full text-muted lg:basis-auto" data-testid="counts-status" data-source={source ?? ""} data-count1={grid?.count1 ?? ""} data-period={grid?.period ?? ""}>
          {grid?.count1 === null || !grid
            ? beatsQ.data?.reason ?? "Set Count 1 at the playhead to lay out the 8-counts."
            : `Count 1 at ${formatTime(grid.count1)} · beat ${grid.period.toFixed(2)} s (≈ ${bpm} BPM) · ${
                source === "audio" ? `beats from the reference audio (${Math.round((beatsQ.data?.confidence ?? 0) * 100)}% confidence)` : source === "manual" ? "spacing from your second beat" : "default spacing — mark a second beat to correct it"
              }`}
        </span>
        <span className="ml-auto text-faint" data-testid="practice-saved" data-state={save.isPending ? "saving" : save.isError ? "error" : save.isSuccess ? "saved" : "idle"}>
          {save.isPending ? "Saving…" : save.isError ? "Not saved" : save.isSuccess ? "Saved with this comparison" : ""}
        </span>
      </div>

      <div className="overflow-x-auto rounded-lg border border-border bg-surface-2">
        <div
          ref={lane}
          className="relative h-21 select-none"
          style={{ minWidth: `${Math.max(24, sections.length * 10)}rem` }}
          data-testid="counts-track"
        >
          {loop && loop.end > t0 && loop.start < t1 && (
            <div
              className="pointer-events-none absolute inset-y-0 z-1 border-x border-info/45 bg-info/10"
              style={{ left: pos(loop.start), width: `calc(${pos(loop.end)} - ${pos(loop.start)})` }}
              data-testid="count-loop-range"
            />
          )}
          {sections.map((section) => {
            const sectionActive = active?.index === section.index;
            const beats = section.beats.filter((beat) => beat < section.end - 1e-6);
            const firstCount = section.index * 8 + 1;
            return (
              <div
                key={section.index}
                className={cn(
                  "absolute inset-y-0 min-w-0 border-r border-border",
                  sectionActive && "bg-info/7",
                  selected === section.index && "ring-1 ring-inset ring-info/40",
                )}
                style={{ left: pos(section.start), width: `calc(${pos(section.end)} - ${pos(section.start)})` }}
              >
                <button
                  type="button"
                  className={cn(
                    "relative z-2 block h-8 w-full truncate border-b border-border px-2 text-center text-xs font-semibold tabular transition-colors hover:bg-surface-3 hover:text-text focus-visible:z-10 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-info",
                    sectionActive || selected === section.index ? "text-text" : "text-muted",
                  )}
                  onClick={() => {
                    setSelected(section.index);
                    onSeekSection(section.start);
                  }}
                  data-testid="count-section"
                  data-index={section.index}
                  data-start={section.start}
                  data-end={section.end}
                  aria-label={`8-count ${section.index + 1}, counts ${firstCount} to ${firstCount + beats.length - 1}`}
                  title={`${formatTime(section.start)}–${formatTime(section.end)}`}
                >
                  {firstCount}–{firstCount + beats.length - 1}
                </button>
                {beats.map((beat, index) => {
                  const next = beats[index + 1] ?? section.end;
                  const width = section.end - section.start;
                  const current = sectionActive && activeBeat === index;
                  return (
                    <button
                      key={index}
                      type="button"
                      className={cn(
                        "absolute top-8 bottom-0 z-2 flex items-start justify-center border-l border-border px-0.5 pt-1 text-center text-xs tabular transition-colors hover:bg-surface-3/70 hover:text-text focus-visible:z-10 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-info",
                        current ? "bg-info/20 font-semibold text-text" : "text-muted",
                      )}
                      style={{ left: `${((beat - section.start) / width) * 100}%`, width: `${((next - beat) / width) * 100}%` }}
                      onClick={() => {
                        setSelected(section.index);
                        onSeekSection(beat);
                      }}
                      aria-label={`Count ${firstCount + index}, 8-count ${section.index + 1}`}
                      aria-current={current ? "true" : undefined}
                      data-testid="count-beat"
                      data-time={beat}
                    >
                      {firstCount + index}
                    </button>
                  );
                })}
              </div>
            );
          })}
          {waveformPath && (
            <svg
              className="pointer-events-none absolute inset-x-0 bottom-2 z-2 h-5 w-full text-faint/65"
              viewBox="0 0 1000 18"
              preserveAspectRatio="none"
              role="img"
              aria-label="Reference audio waveform"
            >
              <path d={waveformPath} fill="none" stroke="currentColor" vectorEffect="non-scaling-stroke" />
            </svg>
          )}
          {time >= t0 && time <= t1 && (
            <div
              className="pointer-events-none absolute bottom-0 top-8 z-3 w-px bg-info"
              style={{ left: pos(time) }}
              aria-hidden="true"
            >
              <span className="absolute -left-1 top-0 size-2 rounded-full bg-info" />
            </div>
          )}
          {grid?.count1 !== null && grid?.count1 !== undefined && (
            <span
              className="absolute -top-1 z-10 flex h-[calc(100%+8px)] w-3 -translate-x-1/2 cursor-ew-resize items-start justify-center"
              style={{ left: pos(grid.count1) }}
              onPointerDown={drag((t) => edit((d) => ({ ...d, count1_s: placeCount1(t, d) })))}
              data-testid="count1-flag"
              data-time={grid.count1}
              title="Count 1 — drag to move"
            >
              <span className="rounded bg-accent px-1 text-[10px] font-bold text-on-accent">1</span>
            </span>
          )}
          {draft.spacing_marker_s !== null && draft.beat_source === "manual" && (
            <span
              className="absolute -top-1 z-10 flex h-[calc(100%+8px)] w-3 -translate-x-1/2 cursor-ew-resize items-start justify-center"
              style={{ left: pos(draft.spacing_marker_s) }}
              onPointerDown={drag((t) =>
                edit((d) => {
                  const m = Math.round(t * 1000) / 1000;
                  const c1 = d.count1_s ?? grid?.count1 ?? null;
                  return { ...d, spacing_marker_s: m, spacing_beats: c1 !== null && grid ? beatsBetween(c1, m, grid.period) : d.spacing_beats };
                }),
              )}
              data-testid="second-beat-flag"
              data-time={draft.spacing_marker_s}
              title="Second beat (sets the spacing) — drag to correct"
            >
              <span className="rounded bg-warn px-1 text-[10px] font-bold text-black">•</span>
            </span>
          )}
          {draft.markers.map((mk) => (
            <span
              key={mk.id}
              className="absolute bottom-0 z-10 flex -translate-x-1/2 cursor-ew-resize flex-col items-center"
              style={{ left: pos(mk.time_s) }}
              onPointerDown={drag((t) => edit((d) => ({ ...d, markers: d.markers.map((x) => (x.id === mk.id ? { ...x, time_s: Math.round(t * 1000) / 1000 } : x)) })))}
              data-testid="choreo-marker"
              data-id={mk.id}
              data-time={mk.time_s}
              data-label={mk.label}
            >
              <Flag className="size-3 text-perf" />
            </span>
          ))}
        </div>
      </div>

      {draft.markers.length > 0 && (
        <div className="flex flex-wrap gap-1.5 text-[11px]" aria-label="Choreography markers">
          {[...draft.markers].sort((a, b) => a.time_s - b.time_s).map((mk) => (
            <span key={mk.id} className="flex items-center gap-1 rounded-md border border-border bg-surface-2 px-1.5 py-0.5" data-testid="marker-chip" data-id={mk.id}>
              <button type="button" className="tabular text-faint hover:text-text" onClick={() => onSeekSection(mk.time_s)} title="Go to this marker">
                {formatTime(mk.time_s)}
              </button>
              {editing === mk.id ? (
                <input
                  autoFocus
                  className="w-28 rounded bg-surface px-1 text-text outline-none"
                  defaultValue={mk.label}
                  data-testid="marker-input"
                  onBlur={(e) => {
                    const label = e.currentTarget.value.trim().slice(0, 80) || mk.label;
                    edit((d) => ({ ...d, markers: d.markers.map((x) => (x.id === mk.id ? { ...x, label } : x)) }));
                    setEditing(null);
                  }}
                  onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
                />
              ) : (
                <button type="button" className="font-medium hover:underline" onClick={() => setEditing(mk.id)} data-testid="marker-label" title="Rename">
                  {mk.label}
                </button>
              )}
              <IconButton label="Delete marker" size="xs" icon={<Trash2 className="size-3" />} onClick={() => edit((d) => ({ ...d, markers: d.markers.filter((x) => x.id !== mk.id) }))} />
            </span>
          ))}
        </div>
      )}

      {sel && (
        <div className="space-y-1.5 rounded-lg border border-border bg-surface-2 px-3 py-2 text-xs" data-testid="section-panel" data-index={sel.index}>
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold">8-count {sel.index + 1}</span>
            <span className="tabular text-muted">
              {formatTime(sel.start)}–{formatTime(sel.end)}
            </span>
            {!musicConfirmed && <Badge tone="warn">music sync not confirmed — your video is placed by movement</Badge>}
            <Button size="xs" variant="primary" className="ml-auto" icon={<Repeat className="size-3.5" />} onClick={() => onLoopSection(sel.start, sel.end)} data-testid="loop-section">
              Loop this 8-count
            </Button>
          </div>
          <div data-testid="section-findings" data-count={sectionFindings.length}>
            {sectionFindings.length === 0 ? (
              <p className="text-muted">No reliable difference was found in this 8-count.</p>
            ) : (
              <ul className="space-y-1">
                {sectionFindings.map((f) => (
                  <li key={f.id} className="flex items-start gap-2">
                    <span className="flex-1">{f.message}</span>
                    <Button size="xs" variant="ghost" icon={<Repeat className="size-3" />} onClick={() => onReplayFinding(f)}>
                      Replay
                    </Button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
