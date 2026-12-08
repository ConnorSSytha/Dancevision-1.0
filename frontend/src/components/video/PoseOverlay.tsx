/**
 * 2D skeleton overlay for a <VideoPlayer>. Redraws on every presented video frame and always shows
 * the pose of the frame on screen (see lib/pose.ts). Nothing is drawn in tracking gaps.
 * Joints below `minConfidence` — and every joint of a low-confidence frame — are drawn faded +
 * dashed (shown, but visibly uncertain); below `hideBelow` they are not drawn at all. Never invents
 * missing joints.
 */
import { useEffect, useRef } from "react";
import { gapEstimateAt, pose2DAt } from "@/lib/pose";
import type { PoseData } from "@/types/api";
import { useVideoOverlay, videoToStage } from "./VideoPlayer";

export interface PoseOverlayProps {
  data: PoseData | null | undefined;
  /** CSS color or a design token name like "--dv-ref". */
  color?: string;
  minConfidence?: number;
  hideBelow?: number;
  highlightJoints?: readonly string[];
  highlightColor?: string;
  lineWidth?: number;
  /** Map player time -> pose time (e.g. to show the aligned reference pose on a performance video). */
  timeMap?: (t: number) => number | null;
  /** Draw as a dashed "ghost" (e.g. reference pose projected onto the performance). */
  ghost?: boolean;
  /** Draw the tracked dancer's bounding box. */
  showBox?: boolean;
  /** Bridge very short gaps of the same dancer with a dashed, labelled playback-only estimate. */
  estimate?: boolean;
}

export function resolveColor(color: string): string {
  if (color.startsWith("--")) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(color).trim();
    return v || "#ffffff";
  }
  return color;
}

export function PoseOverlay({
  data,
  color = "--dv-ref",
  minConfidence = 0.5,
  hideBelow = 0.1,
  highlightJoints,
  highlightColor = "--dv-bad",
  lineWidth = 3,
  timeMap,
  ghost = false,
  showBox = false,
  estimate = false,
}: PoseOverlayProps) {
  const { time, rect } = useVideoOverlay();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawRef = useRef<((t: number) => void) | null>(null);
  const propsRef = useRef({ data, color, minConfidence, hideBelow, highlightJoints, highlightColor, lineWidth, timeMap, ghost, showBox, rect, estimate });
  propsRef.current = { data, color, minConfidence, hideBelow, highlightJoints, highlightColor, lineWidth, timeMap, ghost, showBox, rect, estimate };

  useEffect(() => {
    const draw = (t: number) => {
      const canvas = canvasRef.current;
      const p = propsRef.current;
      if (!canvas) return;
      const parent = canvas.parentElement;
      if (!parent) return;
      const dpr = window.devicePixelRatio || 1;
      const w = parent.clientWidth;
      const h = parent.clientHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        canvas.style.width = `${w}px`;
        canvas.style.height = `${h}px`;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (!p.data || !p.rect) return;
      const tt = p.timeMap ? p.timeMap(t) : t;
      if (tt === null || tt === undefined) return;
      const sample = pose2DAt(p.data, tt);
      canvas.dataset.poseFrame = sample ? String(p.data.frame_indices[sample.index]) : "";
      canvas.dataset.poseStatus = sample ? sample.status : "outside";
      if (!sample) return;
      if (!sample.detected) {
        const est = p.estimate ? gapEstimateAt(p.data, tt) : null;
        if (!est) return;
        // Playback-only estimate: dashed, faded and labelled; never part of scores or feedback.
        canvas.dataset.poseStatus = "estimate";
        const escale = Math.max(0.6, Math.min(1.6, p.rect.height / 600));
        const ecol = resolveColor(p.color);
        const ep = est.points.map((q) => (q ? videoToStage(p.rect!, q[0], q[1]) : null));
        ctx.setLineDash([3 * escale, 4 * escale]);
        ctx.globalAlpha = 0.6;
        ctx.strokeStyle = ecol;
        ctx.lineWidth = 2 * escale;
        for (const [a, b] of p.data.bones) {
          const pa = ep[a];
          const pb = ep[b];
          if (!pa || !pb) continue;
          ctx.beginPath();
          ctx.moveTo(pa[0], pa[1]);
          ctx.lineTo(pb[0], pb[1]);
          ctx.stroke();
        }
        ctx.setLineDash([]);
        const anchor = ep.find((q) => q);
        if (anchor) {
          ctx.globalAlpha = 0.9;
          ctx.fillStyle = ecol;
          ctx.font = `${Math.round(11 * escale)}px system-ui, sans-serif`;
          ctx.fillText("estimate", anchor[0] + 6, anchor[1] - 6);
        }
        ctx.globalAlpha = 1;
        return;
      }
      const frameUncertain = sample.status === "low_confidence";
      const col = resolveColor(p.color);
      const hiCol = resolveColor(p.highlightColor);
      const hi = new Set(p.highlightJoints ?? []);
      const names = p.data.joint_names;
      const pts = sample.points.map((q) => (q ? videoToStage(p.rect!, q[0], q[1]) : null));
      const scale = Math.max(0.6, Math.min(1.6, p.rect.height / 600));
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      if (p.showBox && p.data.bbox[sample.index]) {
        const b = p.data.bbox[sample.index]!;
        const [x1, y1] = videoToStage(p.rect, b[0], b[1]);
        const [x2, y2] = videoToStage(p.rect, b[2], b[3]);
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.5;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.globalAlpha = 1;
      }

      for (const [a, b] of p.data.bones) {
        const pa = pts[a];
        const pb = pts[b];
        if (!pa || !pb) continue;
        const c = Math.min(sample.conf[a], sample.conf[b]);
        if (c < p.hideBelow) continue;
        const uncertain = frameUncertain || c < p.minConfidence;
        ctx.setLineDash(p.ghost || uncertain ? [6 * scale, 5 * scale] : []);
        ctx.globalAlpha = uncertain ? 0.35 : p.ghost ? 0.7 : 0.95;
        ctx.strokeStyle = hi.has(names[a]) && hi.has(names[b]) ? hiCol : col;
        ctx.lineWidth = p.lineWidth * scale * (hi.has(names[a]) && hi.has(names[b]) ? 1.6 : 1);
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      pts.forEach((q, j) => {
        if (!q) return;
        const c = sample.conf[j];
        if (c < p.hideBelow) return;
        const isHi = hi.has(names[j]);
        ctx.globalAlpha = frameUncertain || c < p.minConfidence ? 0.35 : 1;
        ctx.fillStyle = isHi ? hiCol : col;
        ctx.beginPath();
        ctx.arc(q[0], q[1], (isHi ? 5.5 : 3.2) * scale, 0, Math.PI * 2);
        ctx.fill();
        if (isHi) {
          ctx.strokeStyle = "rgba(0,0,0,0.6)";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      });
      ctx.globalAlpha = 1;
    };
    drawRef.current = draw;
    draw(time.getTime());
    const off = time.subscribe(draw);
    return () => {
      off();
      drawRef.current = null;
    };
  }, [time]);

  // Redraw immediately when inputs change while the video is paused.
  useEffect(() => {
    const id = requestAnimationFrame(() => drawRef.current?.(time.getTime()));
    return () => cancelAnimationFrame(id);
  }, [time, data, color, highlightJoints, highlightColor, lineWidth, timeMap, ghost, showBox, rect, minConfidence, hideBelow, estimate]);

  return <canvas ref={canvasRef} className="absolute inset-0" data-testid="pose-overlay" />;
}
