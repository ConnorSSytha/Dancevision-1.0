/**
 * Music sync for a comparison: shows how the two videos are synchronised to the music (same
 * recording, audio match, marked beat) or why they are not, and lets the performer mark the same
 * audible beat in both clips, preview the resulting offset (client-side only) and save it. Saving
 * re-computes the comparison in the background; the current result stays on screen — and at the same
 * link — until the new one is saved, and also if re-computing fails.
 */
import { Check, ChevronLeft, ChevronRight, Eye, EyeOff, Music2, Play, RotateCcw, Save, Target } from "lucide-react";
import { useState } from "react";
import { Badge, Button, Card, Callout, cn } from "@/components/ui";
import { CandidateWaveform } from "@/components/comparison/CandidateWaveform";
import { usePlayerTime } from "@/components/project/TrimEditor";
import type { VideoPlayerHandle } from "@/components/video/VideoPlayer";
import { useRealignComparison } from "@/hooks/queries";
import { anchorFor, describeOffset, offsetFromBeats } from "@/lib/beatSync";
import { formatTime } from "@/lib/format";
import { errorMessage } from "@/services/http";
import { isActive, type ComparisonDetail, type ComparisonResult } from "@/types/api";

const signed = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)} s`;

export function BeatSyncPanel({
  cmp,
  result,
  master,
  follower,
  perfFps,
  preview,
  onPreview,
  marking,
  onMarking,
}: {
  cmp: ComparisonDetail;
  result: ComparisonResult;
  master: React.RefObject<VideoPlayerHandle | null>;
  follower: React.RefObject<VideoPlayerHandle | null>;
  perfFps: number;
  /** Offset being previewed (not saved), or null. */
  preview: number | null;
  onPreview: (offset: number | null) => void;
  /** While marking, the clips are unlinked so each can be moved to the beat on its own. */
  marking: boolean;
  onMarking: (on: boolean) => void;
}) {
  const timing = result.summary.timing;
  const realign = useRealignComparison(cmp.id);
  const refT = usePlayerTime(master);
  const perfT = usePlayerTime(follower);
  const [refBeat, setRefBeat] = useState<number | null>(null);
  const [perfBeat, setPerfBeat] = useState<number | null>(null);
  const [draft, setDraft] = useState<number | null>(null);
  const pending = cmp.pending_realign;
  const busy = realign.isPending || (pending ? isActive(pending.status) : false);
  const frame = 1 / (perfFps > 0 ? perfFps : 30);
  const nudges = [
    { id: "minus-tenth", label: "−0.1 s", delta: -0.1 },
    { id: "minus-frame", label: "−1 frame", delta: -frame },
    { id: "plus-frame", label: "+1 frame", delta: frame },
    { id: "plus-tenth", label: "+0.1 s", delta: 0.1 },
  ];
  const synced = timing.offset_source === "source" || timing.offset_source === "audio" || timing.offset_source === "manual";
  const candidates = !synced || !timing.available ? (timing.audio_candidates ?? []) : [];
  const confirmNeeded = !!timing.needs_confirmation && candidates.length > 0;
  const refStart = result.alignment.ref_times_s[0] ?? 0;

  const setOffset = (v: number | null) => {
    const r = v === null ? null : Math.round(v * 1000) / 1000;
    setDraft(r);
    if (preview !== null) onPreview(r);
  };
  const startPreview = (v: number) => {
    onMarking(false);
    onPreview(v);
    const start = Math.max(0, (refBeat ?? master.current?.getTime() ?? 0) - 1.0);
    master.current?.seek(start);
    void master.current?.play().catch(() => undefined);
  };
  /** Listen to an offset: preview it (nothing is saved) from the start of the compared stretch. */
  const audition = (v: number) => {
    onMarking(false);
    onPreview(v);
    setDraft(v);
    master.current?.seek(Math.max(0, refStart, -v));
    void master.current?.play().catch(() => undefined);
  };
  const save = (anchors: { ref_time_s: number; perf_time_s: number }[], confirmation: "candidate" | "beat" | null = "beat") => {
    realign.mutate(
      { options: { ...cmp.options, sync_offset_s: null, anchors, sync_confirmation: anchors.length ? confirmation : null } },
      {
        onSuccess: () => {
          onPreview(null);
          onMarking(false);
        },
      },
    );
  };

  return (
    <Card className="space-y-4 px-4 py-4 sm:px-5" data-testid="beat-panel">
      <div className="flex flex-wrap items-center gap-2">
        <Music2 className="size-4 text-accent" />
        <h2 className="text-sm font-semibold">Music sync</h2>
        {timing.available && timing.offset_source === "source" && <Badge tone="ok">same recording · source timestamps</Badge>}
        {timing.available && timing.offset_source === "audio" && <Badge tone="ok">matched by the music</Badge>}
        {timing.available && timing.offset_source === "manual" && (
          <Badge tone="ok">{timing.confirmation === "candidate" ? "confirmed by you · audio candidate" : "your marked beat"}</Badge>
        )}
        {!timing.available && <Badge tone="warn">timing not assessed</Badge>}
        <span className="ml-auto text-xs text-muted" data-testid="saved-offset" data-offset={timing.global_offset_s}>
          {timing.available ? `Offset ${signed(timing.global_offset_s)}` : ""}
        </span>
      </div>
      {pending && (
        <div data-testid="pending-realign" data-status={pending.status}>
          {isActive(pending.status) ? (
            <Callout tone="info" title="Re-computing with your offset…">
              The result below stays until the new one is saved.
            </Callout>
          ) : (
            <Callout tone="bad" title="Saving the new offset did not work">
              {pending.error} {pending.error_hint} The previous result is still shown.
            </Callout>
          )}
        </div>
      )}
      <div className="grid items-start gap-4 lg:grid-cols-2">
        <section
          aria-label={timing.available ? "Aligned audio" : "Audio candidates"}
          className="min-w-0 space-y-3 rounded-lg border border-border bg-surface-2 p-3 sm:p-4"
        >
          <h3 className="text-sm font-semibold">{timing.available ? "Aligned audio" : "Audio candidates"}</h3>
          {confirmNeeded && !pending && (
            <div className="space-y-3" data-testid="confirm-sync">
              <p className="text-xs leading-relaxed text-muted">
                These offsets fit nearly equally well. Audition them and confirm the one where the beats line up.
              </p>
              <ul className="space-y-2">
                {candidates.slice(0, 3).map((c, i) => {
                  const on = preview !== null && Math.abs(preview - c.offset_s) < 0.0005;
                  return (
                    <li
                      key={c.offset_s}
                      className={cn("rounded-lg border border-border bg-surface p-2.5 transition-colors", on && "border-accent bg-accent-soft")}
                      data-testid="sync-candidate"
                      data-offset={c.offset_s}
                      data-active={on ? "true" : "false"}
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <Button
                          size="xs"
                          variant={on ? "subtle" : "secondary"}
                          icon={<Play className="size-3" />}
                          onClick={() => audition(c.offset_s)}
                          aria-pressed={on}
                          data-testid="audition-candidate"
                        >
                          {on ? "Previewing" : "Audition"}
                        </Button>
                        <span className="tabular text-sm font-semibold">{signed(c.offset_s)}</span>
                        {i === 0 && <span className="text-[11px] text-muted">Best match</span>}
                        <Button
                          className="ml-auto"
                          size="xs"
                          variant={on ? "primary" : "secondary"}
                          disabled={busy}
                          loading={realign.isPending && draft === c.offset_s}
                          onClick={() => {
                            setDraft(c.offset_s);
                            save([anchorFor(c.offset_s, Math.max(refStart, -c.offset_s))], "candidate");
                          }}
                          data-testid="confirm-candidate"
                        >
                          Confirm
                        </Button>
                      </div>
                      <CandidateWaveform comparisonId={cmp.id} offset={c.offset_s} />
                      <p className="tabular mt-1.5 text-[11px] text-muted">
                        Match {c.correlation.toFixed(2)} · {c.overlap_s.toFixed(1)} s shared audio
                      </p>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
          {!timing.available && timing.omitted_reason && (
            <p className="text-xs leading-relaxed text-muted" data-testid="timing-reason">{timing.omitted_reason}</p>
          )}
          {timing.available && (
            <div className="space-y-2">
              {Math.abs(timing.expected_tempo_ratio - 1) < 0.001 && (
                <CandidateWaveform comparisonId={cmp.id} offset={timing.global_offset_s} />
              )}
              <p className="text-xs leading-relaxed text-muted">
                {timing.offset_source === "audio" ? "The music match aligns both videos." : "Use the beat controls to review or adjust the saved alignment."}
              </p>
            </div>
          )}
          {preview !== null && (
            <p className={cn("flex items-center gap-1 text-accent")} data-testid="preview-active">
              <Check className="size-3.5" /> Previewing {signed(preview)} — not saved yet.
            </p>
          )}
        </section>
        <section aria-label="Match the same beat" className="min-w-0 space-y-3 rounded-lg border border-border bg-surface-2 p-3 sm:p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">Match the same beat</h3>
            <Button
              size="xs"
              variant={marking ? "subtle" : "secondary"}
              onClick={() => onMarking(!marking)}
              aria-pressed={marking}
              data-testid="toggle-marking"
            >
              {marking ? "Link the videos again" : "Move each video separately"}
            </Button>
          </div>
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface px-2 py-1.5 text-xs">
              <Button
                size="xs"
                variant="ghost"
                icon={<Target className="size-3.5 text-ref" />}
                onClick={() => {
                  const time = master.current?.getTime() ?? 0;
                  setRefBeat(time);
                  if (perfBeat !== null) setOffset(offsetFromBeats(time, perfBeat));
                }}
                data-testid="mark-ref-beat"
              >
                Mark beat in reference
              </Button>
              <span className="tabular px-1 text-muted">{refBeat !== null ? `at ${formatTime(refBeat)}` : `now ${formatTime(refT)}`}</span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface px-2 py-1.5 text-xs">
              <Button
                size="xs"
                variant="ghost"
                icon={<Target className="size-3.5 text-perf" />}
                onClick={() => {
                  const time = follower.current?.getTime() ?? 0;
                  setPerfBeat(time);
                  if (refBeat !== null) setOffset(offsetFromBeats(refBeat, time));
                }}
                data-testid="mark-perf-beat"
              >
                Mark the same beat in your video
              </Button>
              <span className="tabular px-1 text-muted">{perfBeat !== null ? `at ${formatTime(perfBeat)}` : `now ${formatTime(perfT)}`}</span>
            </div>
          </div>

          {marking && (
            <div className="flex flex-wrap items-center gap-1 text-xs" aria-label="Move your video">
              <span className="text-muted">Your video</span>
              <Button size="xs" variant="ghost" onClick={() => follower.current?.seek((follower.current?.getTime() ?? 0) - 0.5)} data-testid="perf-back-half">−0.5 s</Button>
              <Button size="xs" variant="ghost" icon={<ChevronLeft className="size-3.5" />} onClick={() => follower.current?.stepFrame(-1)} data-testid="perf-prev-frame">frame</Button>
              <Button size="xs" variant="ghost" icon={<ChevronRight className="size-3.5" />} onClick={() => follower.current?.stepFrame(1)} data-testid="perf-next-frame">frame</Button>
              <Button size="xs" variant="ghost" onClick={() => follower.current?.seek((follower.current?.getTime() ?? 0) + 0.5)} data-testid="perf-fwd-half">+0.5 s</Button>
              <Button size="xs" variant="ghost" onClick={() => follower.current?.toggle()} data-testid="perf-toggle">Play/pause</Button>
            </div>
          )}
          {draft === null ? (
            <p className="text-xs text-muted">Mark the beat in both videos or audition a candidate to set the offset.</p>
          ) : (
            <div className="space-y-2 border-t border-border pt-2.5 text-xs">
              <p data-testid="draft-offset" data-offset={draft}>
                <span className="tabular font-semibold">{signed(draft)}</span> — {describeOffset(draft)}
              </p>
              <div className="flex flex-wrap items-center gap-1">
                <span className="text-muted">Adjust</span>
                {nudges.map(({ id, label, delta }) => (
                  <Button key={id} size="xs" variant="ghost" onClick={() => setOffset(draft + delta)} data-testid={`offset-nudge-${id}`}>
                    {label}
                  </Button>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {preview === null ? (
                  <Button size="xs" variant="secondary" icon={<Eye className="size-3.5" />} onClick={() => startPreview(draft)} data-testid="preview-offset">
                    Preview
                  </Button>
                ) : (
                  <Button size="xs" variant="secondary" icon={<EyeOff className="size-3.5" />} onClick={() => onPreview(null)} data-testid="stop-preview">
                    Stop preview
                  </Button>
                )}
                <Button
                  className="ml-auto"
                  size="xs"
                  variant="primary"
                  icon={<Save className="size-3.5" />}
                  loading={realign.isPending}
                  disabled={busy}
                  onClick={() => save([anchorFor(draft, refBeat ?? Math.max(0, refStart, -draft))], "beat")}
                  data-testid="save-offset"
                >
                  Save alignment
                </Button>
              </div>
            </div>
          )}
          {timing.offset_source === "manual" && (
            <Button size="xs" variant="ghost" icon={<RotateCcw className="size-3.5" />} disabled={busy} onClick={() => save([], null)} data-testid="auto-sync">
              Use automatic sync again
            </Button>
          )}
          {realign.isError && <p role="alert" className="text-xs text-bad">{errorMessage(realign.error)}</p>}
        </section>
      </div>
    </Card>
  );
}
