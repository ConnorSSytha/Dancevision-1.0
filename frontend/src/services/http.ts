/**
 * Minimal typed HTTP layer. All backend errors have the shape
 * `{ error: { code, message, hint, details } }` and are thrown as ApiError.
 */

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly hint: string | null;
  readonly details: Record<string, unknown>;

  constructor(status: number, code: string, message: string, hint?: string | null, details?: Record<string, unknown>) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.hint = hint ?? null;
    this.details = details ?? {};
  }
}

export function isApiError(e: unknown): e is ApiError {
  return e instanceof ApiError;
}

/** Human-readable message for any thrown value (includes the recovery hint when present). */
export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) return e.hint ? `${e.message} — ${e.hint}` : e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

type Query = Record<string, string | number | boolean | null | undefined>;

export function withQuery(path: string, query?: Query): string {
  if (!query) return path;
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v === undefined || v === null) continue;
    params.set(k, String(v));
  }
  const qs = params.toString();
  return qs ? `${path}?${qs}` : path;
}

async function parseError(res: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* non-JSON error */
  }
  const err = (body as { error?: { code?: string; message?: string; hint?: string | null; details?: Record<string, unknown> } } | null)?.error;
  if (err?.message) {
    return new ApiError(res.status, err.code ?? "error", err.message, err.hint, err.details);
  }
  const detail = (body as { detail?: unknown } | null)?.detail;
  const msg = typeof detail === "string" ? detail : `${res.status} ${res.statusText || "Request failed"}`;
  return new ApiError(res.status, "http_error", msg);
}

async function request<T>(method: string, path: string, body?: unknown, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method,
      headers: body !== undefined && !(body instanceof FormData) ? { "Content-Type": "application/json" } : undefined,
      body: body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body),
      ...init,
    });
  } catch (e) {
    throw new ApiError(0, "network_error", "Cannot reach the DanceVision backend.", "Is the backend running on 127.0.0.1:8000?", {
      cause: String(e),
    });
  }
  if (!res.ok) throw await parseError(res);
  if (res.status === 204) return undefined as T;
  const ct = res.headers.get("content-type") ?? "";
  if (ct.includes("application/json")) return (await res.json()) as T;
  return (await res.text()) as unknown as T;
}

export const http = {
  get: <T>(path: string, query?: Query, init?: RequestInit) => request<T>("GET", withQuery(path, query), undefined, init),
  post: <T>(path: string, body?: unknown, query?: Query) => request<T>("POST", withQuery(path, query), body),
  put: <T>(path: string, body?: unknown) => request<T>("PUT", path, body),
  patch: <T>(path: string, body?: unknown) => request<T>("PATCH", path, body),
  del: <T = void>(path: string, query?: Query) => request<T>("DELETE", withQuery(path, query)),
};

/**
 * Multipart upload with progress (fetch has no upload progress events).
 * Resolves with the parsed JSON body.
 */
export function uploadWithProgress<T>(
  path: string,
  form: FormData,
  onProgress?: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    xhr.responseType = "text";
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) onProgress(ev.loaded / ev.total);
    };
    xhr.onerror = () =>
      reject(new ApiError(0, "network_error", "Upload failed: cannot reach the backend.", "Check that the backend is running."));
    xhr.onabort = () => reject(new ApiError(0, "aborted", "Upload cancelled."));
    xhr.onload = () => {
      const text = xhr.responseText;
      let body: unknown = null;
      try {
        body = text ? JSON.parse(text) : null;
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body as T);
        return;
      }
      const err = (body as { error?: { code?: string; message?: string; hint?: string | null; details?: Record<string, unknown> } } | null)?.error;
      reject(new ApiError(xhr.status, err?.code ?? "http_error", err?.message ?? `Upload failed (${xhr.status})`, err?.hint, err?.details));
    };
    signal?.addEventListener("abort", () => xhr.abort());
    xhr.send(form);
  });
}
