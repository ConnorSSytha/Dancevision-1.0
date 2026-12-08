/**
 * Interactive layer for drawing a box on a <VideoPlayer> (manual dancer selection).
 * Rendered as a child of the player, i.e. inside the (possibly mirrored) overlay stage; it
 * re-enables pointer events for itself.
 *
 * The box is a *draft* owned by the parent (`draft` / `onDraft`) and kept in working-video pixels,
 * so it stays on the dancer when the stage is resized, expanded/collapsed or mirrored; the parent
 * decides when to save it. The drag in progress is also tracked in video pixels.
 */
import { useRef, useState } from "react";
import { useVideoOverlay, type ContentRect } from "./VideoPlayer";

export type VideoBox = [number, number, number, number];

/** Stage CSS px (unmirrored layout coordinates) -> working-video px, clamped to the frame. */
function toVideo(rect: ContentRect, sx: number, sy: number): [number, number] {
  const x = ((sx - rect.x) / rect.width) * rect.videoWidth;
  const y = ((sy - rect.y) / rect.height) * rect.videoHeight;
  return [Math.min(rect.videoWidth, Math.max(0, x)), Math.min(rect.videoHeight, Math.max(0, y))];
}

/** Working-video box -> stage CSS px style. */
function boxStyle(rect: ContentRect, b: readonly number[]): React.CSSProperties {
  const sx = rect.width / rect.videoWidth;
  const sy = rect.height / rect.videoHeight;
  return {
    left: rect.x + Math.min(b[0], b[2]) * sx,
    top: rect.y + Math.min(b[1], b[3]) * sy,
    width: Math.abs(b[2] - b[0]) * sx,
    height: Math.abs(b[3] - b[1]) * sy,
  };
}

export function BoxDrawLayer({
  draft,
  onDraft,
  minSizePx = 12,
}: {
  /** The box drawn so far (working-video px), or null. */
  draft: VideoBox | null;
  /** Called with a newly drawn box (big enough), never on a plain click. */
  onDraft: (box: VideoBox) => void;
  /** Minimum box size in working-video pixels. */
  minSizePx?: number;
}) {
  const { rect, mirrored } = useVideoOverlay();
  const layer = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<VideoBox | null>(null);

  /** Pointer position in working-video pixels (the layer is inside the mirror transform). */
  const at = (ev: React.PointerEvent): [number, number] | null => {
    if (!rect || !layer.current) return null;
    const box = layer.current.getBoundingClientRect();
    const x = ev.clientX - box.left;
    return toVideo(rect, mirrored ? box.width - x : x, ev.clientY - box.top);
  };

  const finish = () => {
    const d = drag;
    setDrag(null);
    if (!d) return;
    const box: VideoBox = [Math.min(d[0], d[2]), Math.min(d[1], d[3]), Math.max(d[0], d[2]), Math.max(d[1], d[3])];
    if (box[2] - box[0] >= minSizePx && box[3] - box[1] >= minSizePx) onDraft(box.map((v) => Math.round(v * 10) / 10) as VideoBox);
  };

  const shown = drag ?? draft;
  return (
    <div
      ref={layer}
      className="pointer-events-auto absolute inset-0 cursor-crosshair touch-none"
      data-testid="box-draw-layer"
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        const p = at(e);
        if (!p) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        setDrag([p[0], p[1], p[0], p[1]]);
      }}
      onPointerMove={(e) => {
        if (!drag) return;
        const p = at(e);
        if (p) setDrag([drag[0], drag[1], p[0], p[1]]);
      }}
      onPointerUp={finish}
      onPointerCancel={() => setDrag(null)}
    >
      {shown && rect && (
        <div
          data-testid={drag ? "box-drag" : "box-draft"}
          data-box={shown.map((v) => Math.round(v)).join(",")}
          className="absolute border-2 border-dashed border-accent bg-accent/10"
          style={boxStyle(rect, shown)}
        />
      )}
    </div>
  );
}

/** Draws a box given in working-video pixels (e.g. the saved dancer selection). */
export function VideoBoxOverlay({
  box,
  label,
  tone = "accent",
  dashed = true,
}: {
  box: readonly number[];
  label?: string;
  tone?: "accent" | "ref" | "perf" | "warn";
  dashed?: boolean;
}) {
  const { rect, mirrored } = useVideoOverlay();
  if (!rect || box.length !== 4) return null;
  const sx = rect.width / rect.videoWidth;
  const sy = rect.height / rect.videoHeight;
  const color = { accent: "border-accent", ref: "border-ref", perf: "border-perf", warn: "border-warn" }[tone];
  const bg = { accent: "bg-accent", ref: "bg-ref", perf: "bg-perf", warn: "bg-warn" }[tone];
  return (
    <div
      className={`absolute border-2 ${dashed ? "border-dashed" : ""} ${color}`}
      style={{
        left: rect.x + box[0] * sx,
        top: rect.y + box[1] * sy,
        width: (box[2] - box[0]) * sx,
        height: (box[3] - box[1]) * sy,
      }}
    >
      {label && (
        <span
          className={`absolute -top-5 left-0 rounded px-1.5 py-0.5 text-[10px] font-semibold whitespace-nowrap text-black ${bg}`}
          // Keep the label readable when the stage is mirrored.
          style={mirrored ? { transform: "scaleX(-1)", transformOrigin: "left" } : undefined}
        >
          {label}
        </span>
      )}
    </div>
  );
}
