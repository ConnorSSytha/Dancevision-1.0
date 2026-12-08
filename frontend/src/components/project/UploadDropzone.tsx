import { UploadCloud, X } from "lucide-react";
import { useRef, useState, type RefObject } from "react";
import { Button, ErrorBanner, ProgressBar, cn } from "@/components/ui";
import { useUploadVideo } from "@/hooks/queries";
import { formatBytes } from "@/lib/format";
import { ApiError } from "@/services/http";
import type { Video, VideoRole } from "@/types/api";

export const ACCEPTED_EXTENSIONS = [".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"];
const ACCEPT_ATTR = [...ACCEPTED_EXTENSIONS, "video/*"].join(",");

/** Client-side pre-check mirroring the backend's accepted extensions (the backend re-validates). */
export function checkVideoFile(file: File): string | null {
  const dot = file.name.lastIndexOf(".");
  const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : "";
  if (!ACCEPTED_EXTENSIONS.includes(ext)) {
    return `"${file.name}" is not a supported video. Upload ${ACCEPTED_EXTENSIONS.join(", ")} — convert other formats to MP4 (H.264).`;
  }
  if (file.size === 0) return `"${file.name}" is empty.`;
  return null;
}

export function UploadDropzone({
  projectId,
  role,
  title,
  description,
  onUploaded,
  compact = false,
  inputRef,
}: {
  projectId: string;
  role: VideoRole;
  title: string;
  description?: string;
  onUploaded?: (video: Video) => void;
  compact?: boolean;
  inputRef?: RefObject<HTMLInputElement | null>;
}) {
  const localInput = useRef<HTMLInputElement>(null);
  const input = inputRef ?? localInput;
  const abort = useRef<AbortController | null>(null);
  const upload = useUploadVideo(projectId);
  const [over, setOver] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [current, setCurrent] = useState<File | null>(null);
  const [error, setError] = useState<unknown>(null);

  const start = (file: File) => {
    const problem = checkVideoFile(file);
    if (problem) {
      setError(new ApiError(415, "unsupported_media_type", problem));
      return;
    }
    setError(null);
    setCurrent(file);
    setProgress(0);
    abort.current = new AbortController();
    upload.mutate(
      { file, fields: { role, source: "upload" }, onProgress: setProgress, signal: abort.current.signal },
      {
        onSuccess: (video) => onUploaded?.(video),
        onError: (e) => {
          if (e instanceof ApiError && e.code === "aborted") return;
          if (e instanceof ApiError && e.status === 413 && !e.hint) {
            setError(new ApiError(413, "too_large", "The file is larger than the upload limit.", "Trim or compress the video and try again."));
          } else setError(e);
        },
        onSettled: () => {
          setProgress(null);
          setCurrent(null);
        },
      },
    );
  };

  const uploading = progress !== null;
  return (
    <div className="space-y-3">
      <div
        role="button"
        tabIndex={0}
        aria-label={title}
        data-testid={`dropzone-${role}`}
        onClick={() => !uploading && input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && !uploading && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f && !uploading) start(f);
        }}
        className={cn(
          "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed text-center transition-colors",
          compact ? "px-4 py-5" : "px-6 py-10",
          over ? "border-accent bg-accent-soft" : "border-border-strong bg-surface-2 hover:border-accent/60",
          uploading && "cursor-default",
        )}
      >
        <UploadCloud className={cn("text-muted", compact ? "size-5" : "size-7")} />
        <div>
          <p className="text-sm font-medium text-text">{title}</p>
          {description && !compact && <p className="mt-1 text-xs text-muted">{description}</p>}
          <p className="mt-1 text-[11px] text-faint">MP4, MOV, M4V, WEBM, MKV or AVI · drag a file here or click to browse</p>
        </div>
        <input
          ref={input}
          type="file"
          disabled={uploading}
          accept={ACCEPT_ATTR}
          className="hidden"
          data-testid={`file-input-${role}`}
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) start(f);
          }}
        />
      </div>
      {uploading && current && (
        <div className="rounded-xl border border-border bg-surface-2 px-4 py-3" data-testid="upload-progress">
          <div className="mb-2 flex items-center justify-between gap-3 text-xs">
            <span className="truncate text-muted">
              Uploading {current.name} · {formatBytes(current.size)}
            </span>
            <span className="tabular text-faint">{Math.round((progress ?? 0) * 100)}%</span>
          </div>
          <ProgressBar value={progress} />
          <div className="mt-2 flex justify-end">
            <Button size="xs" variant="ghost" icon={<X className="size-3" />} onClick={() => abort.current?.abort()}>
              Cancel upload
            </Button>
          </div>
        </div>
      )}
      {error !== null && <ErrorBanner error={error} title="Upload failed" />}
    </div>
  );
}
