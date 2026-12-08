/**
 * SAM 2 mask overlay for a <VideoPlayer>: tints the tracked dancer's silhouette using the mask
 * frame nearest to the current time (masks are sampled at the segmentation's sample_fps).
 * Frames flagged `lost` are outlined in the warning color instead of filled.
 */
import { useEffect, useMemo, useRef } from "react";
import { nearestIndex } from "@/lib/pose";
import { decodeRle, maskToRgba } from "@/lib/rle";
import type { MaskFrames } from "@/types/api";
import { resolveColor } from "./PoseOverlay";
import { useVideoOverlay } from "./VideoPlayer";

export interface MaskOverlayProps {
  masks: MaskFrames | null | undefined;
  /** CSS color or token name. */
  color?: string;
  opacity?: number;
  timeMap?: (t: number) => number | null;
  /** Hide the mask if the nearest mask frame is farther than this (seconds). */
  maxGap?: number;
}

function hexToRgb(color: string): [number, number, number] {
  const c = color.trim();
  if (c.startsWith("#")) {
    const h = c.length === 4 ? c.slice(1).split("").map((x) => x + x).join("") : c.slice(1, 7);
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  const m = c.match(/\d+(\.\d+)?/g);
  return m && m.length >= 3 ? [Number(m[0]), Number(m[1]), Number(m[2])] : [139, 123, 255];
}

export function MaskOverlay({ masks, color = "--dv-accent", opacity = 0.42, timeMap, maxGap = 0.25 }: MaskOverlayProps) {
  const { time, rect } = useVideoOverlay();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cache = useRef(new Map<number, HTMLCanvasElement>());
  const drawRef = useRef<((t: number) => void) | null>(null);
  const times = useMemo(() => masks?.frames.map((f) => f.time_s) ?? [], [masks]);

  useEffect(() => {
    cache.current.clear();
  }, [masks, color, opacity]);

  useEffect(() => {
    const draw = (t: number) => {
      const canvas = canvasRef.current;
      const parent = canvas?.parentElement;
      if (!canvas || !parent) return;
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
      if (!masks || !rect || !times.length) return;
      const tt = timeMap ? timeMap(t) : t;
      if (tt === null || tt === undefined) return;
      const k = nearestIndex(times, tt, maxGap);
      if (k < 0) return;
      const frame = masks.frames[k];
      let tile = cache.current.get(k);
      if (!tile) {
        const mask = decodeRle(frame.counts, masks.mask_width, masks.mask_height);
        const rgb = hexToRgb(resolveColor(frame.lost ? "--dv-warn" : color));
        const data = maskToRgba(mask, rgb, Math.round(255 * opacity));
        tile = document.createElement("canvas");
        tile.width = masks.mask_width;
        tile.height = masks.mask_height;
        tile.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(data), masks.mask_width, masks.mask_height), 0, 0);
        if (cache.current.size > 300) cache.current.clear();
        cache.current.set(k, tile);
      }
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(tile, rect.x, rect.y, rect.width, rect.height);
    };
    drawRef.current = draw;
    draw(time.getTime());
    const off = time.subscribe(draw);
    return () => {
      off();
      drawRef.current = null;
    };
  }, [time, rect, masks, times, timeMap, maxGap, color, opacity]);

  return <canvas ref={canvasRef} className="absolute inset-0" />;
}
