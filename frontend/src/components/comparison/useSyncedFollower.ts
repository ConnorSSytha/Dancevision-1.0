import { useEffect } from "react";
import type { VideoPlayerHandle } from "@/components/video/VideoPlayer";
import type { TimeMapping } from "@/lib/alignment";

/** Drift (s) above which a playing follower is re-positioned by seeking instead of by rate. */
export const SEEK_DRIFT_S = 0.2;
/** Wall-clock seconds over which smaller drift is corrected through the playback rate. */
const CORRECTION_TIME_S = 0.5;

/**
 * Playback rate for the follower: the mapping's local tempo at the chosen speed, minus a correction
 * that removes `drift` (follower ahead > 0) over ~0.5 s. Clamped relative to the target rate (and to
 * what browsers accept), so slow practice speeds stay slow.
 */
export function followerRate(baseRate: number, slope: number, drift: number): number {
  const target = baseRate * Math.max(0.25, Math.min(4, slope));
  const r = target - drift / CORRECTION_TIME_S;
  return Math.min(16, Math.max(0.0625, Math.min(2 * target, Math.max(0.5 * target, r))));
}

/**
 * Keep a follower video in sync with a master player through a time mapping (reference time ->
 * performance time).
 * * Paused / ended master: the follower pauses on exactly the mapped frame (seek if off by more than
 *   half a frame). Pause, play, seek, rate change and end events of the master trigger a sync.
 * * Playing master: drift is corrected smoothly through the follower's playback rate; only drift
 *   above SEEK_DRIFT_S (or leaving the aligned range) causes a seek, and never while one is pending.
 */
export function useSyncedFollower(
  master: React.RefObject<VideoPlayerHandle | null>,
  follower: React.RefObject<VideoPlayerHandle | null>,
  mapping: TimeMapping | null,
  fps: number,
  baseRate: number,
): void {
  useEffect(() => {
    if (!mapping) return;
    let off: (() => void) | undefined;
    let detach: (() => void) | undefined;
    let raf = 0;
    const frame = 1 / (fps > 0 ? fps : 30);
    const attach = () => {
      const src = master.current?.timeSource;
      const mv = master.current?.video;
      const fv = follower.current?.video;
      if (!src || !mv || !fv) {
        raf = requestAnimationFrame(attach);
        return;
      }
      const sync = (t: number) => {
        const m = master.current?.video;
        const f = follower.current?.video;
        if (!m || !f || f.readyState < 1) return;
        const target = mapping.map(t);
        const drift = f.currentTime - target;
        const inside = mapping.contains(t, frame);
        if (m.paused || m.ended) {
          if (!f.paused) f.pause();
          if (Math.abs(drift) > frame / 2 && !f.seeking) f.currentTime = target;
          return;
        }
        if (!inside) {
          if (!f.paused) f.pause();
          if (Math.abs(drift) > frame / 2 && !f.seeking) f.currentTime = target;
          return;
        }
        if (f.seeking) return;
        if (Math.abs(drift) > SEEK_DRIFT_S) {
          f.currentTime = target;
          return;
        }
        const rate = followerRate(baseRate, mapping.slope(t), drift);
        if (Math.abs(f.playbackRate - rate) > 0.01) f.playbackRate = rate;
        if (f.paused) void f.play().catch(() => undefined);
      };
      const onEvent = () => sync(mv.currentTime);
      const events = ["play", "pause", "ended", "seeked", "ratechange"] as const;
      for (const e of events) mv.addEventListener(e, onEvent);
      // A sync skipped while the follower was still seeking (e.g. the master presented an
      // intermediate frame mid-seek) is caught up when the follower's seek completes.
      fv.addEventListener("seeked", onEvent);
      detach = () => {
        for (const e of events) mv.removeEventListener(e, onEvent);
        fv.removeEventListener("seeked", onEvent);
      };
      sync(src.getTime());
      off = src.subscribe(sync);
    };
    attach();
    return () => {
      cancelAnimationFrame(raf);
      off?.();
      detach?.();
    };
  }, [master, follower, mapping, fps, baseRate]);
}
