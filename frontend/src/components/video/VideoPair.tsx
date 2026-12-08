/**
 * Reference | performance pair of equal-size video areas (Project Workspace and Comparison Studio).
 *
 * * Wide containers: two columns of equal width. The stage height is shared — the largest height at
 *   which either clip fills its column width, capped to a share of the viewport — so a portrait pair
 *   gets two identical stages and `object-fit: contain` shows each whole frame at its aspect ratio.
 * * Narrow containers: the columns stack at full width; each stage takes its own clip's height
 *   (capped by the viewport).
 * * Expanding a side gives it the full width and a taller stage and hides the other side with CSS.
 *   Nothing remounts, so playheads, overlays, the saved selection and a box being drawn survive
 *   expand/collapse (overlays re-measure through the player's ResizeObserver).
 *
 * Each column publishes its stage height as the CSS variable --dv-stage-h; players adopt it with
 * `stageClassName={PAIR_STAGE_CLASS}`.
 */
import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { cn } from "@/components/ui";

export type PairSide = "reference" | "performance";

/** Stage class for players inside a VideoPair column. */
export const PAIR_STAGE_CLASS = "h-[var(--dv-stage-h)]";

export const PAIR_GAP_PX = 12;
/** Containers narrower than this stack the two videos. */
export const PAIR_TWO_COLUMN_MIN_PX = 640;
/** Share of the viewport height a stage may use (side by side / expanded). */
export const PAIR_VIEWPORT_SHARE = 0.68;
export const EXPANDED_VIEWPORT_SHARE = 0.85;
export const MIN_STAGE_PX = 180;

export interface PairLayout {
  twoColumns: boolean;
  /** Stage heights in CSS px: [reference, performance]. */
  heights: [number, number];
}

const aspectOr = (a: number | null | undefined) => (a && Number.isFinite(a) && a > 0 ? a : 16 / 9);

/**
 * Stage heights for a pair. `aspects` are width / height of the two clips (unknown -> 16:9).
 * Side by side, both stages share one height; stacked, each clip gets its own; an expanded side
 * spans the full width.
 */
export function pairLayout(
  containerWidth: number,
  viewportHeight: number,
  aspects: [number | null | undefined, number | null | undefined],
  expanded: PairSide | null = null,
): PairLayout {
  const a = [aspectOr(aspects[0]), aspectOr(aspects[1])] as const;
  const clamp = (h: number, share: number) => Math.round(Math.max(MIN_STAGE_PX, Math.min(viewportHeight * share, h)));
  const width = Math.max(0, containerWidth);
  if (expanded) {
    const i = expanded === "reference" ? 0 : 1;
    const h = clamp(width / a[i], EXPANDED_VIEWPORT_SHARE);
    return { twoColumns: false, heights: [h, h] };
  }
  const twoColumns = width >= PAIR_TWO_COLUMN_MIN_PX;
  if (twoColumns) {
    const col = (width - PAIR_GAP_PX) / 2;
    const h = clamp(Math.max(col / a[0], col / a[1]), PAIR_VIEWPORT_SHARE);
    return { twoColumns, heights: [h, h] };
  }
  return { twoColumns, heights: [clamp(width / a[0], PAIR_VIEWPORT_SHARE), clamp(width / a[1], PAIR_VIEWPORT_SHARE)] };
}

export function VideoPair({
  aspects,
  expanded = null,
  reference,
  performance,
  className,
  testId = "video-pair",
}: {
  /** width / height of the reference and performance clips. */
  aspects: [number | null | undefined, number | null | undefined];
  expanded?: PairSide | null;
  reference: ReactNode;
  performance: ReactNode;
  className?: string;
  testId?: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState(() => ({ w: 0, vh: typeof window === "undefined" ? 800 : window.innerHeight }));
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const update = () => setSize((s) => (s.w === el.clientWidth && s.vh === window.innerHeight ? s : { w: el.clientWidth, vh: window.innerHeight }));
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    window.addEventListener("resize", update);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", update);
    };
  }, []);
  const layout = pairLayout(size.w, size.vh, aspects, expanded);
  const column = (side: PairSide, h: number, content: ReactNode) => (
    <div
      data-testid={`pair-${side}`}
      data-expanded={expanded === side ? "true" : "false"}
      className={cn("min-w-0", expanded && expanded !== side && "hidden")}
      style={{ "--dv-stage-h": `${h}px` } as CSSProperties}
    >
      {content}
    </div>
  );
  return (
    <div
      ref={box}
      data-testid={testId}
      data-columns={layout.twoColumns ? 2 : 1}
      className={cn("grid", layout.twoColumns ? "grid-cols-2" : "grid-cols-1", className)}
      style={{ gap: PAIR_GAP_PX }}
    >
      {column("reference", layout.heights[0], reference)}
      {column("performance", layout.heights[1], performance)}
    </div>
  );
}
