import { QueryClient, QueryClientProvider, useQueryClient } from "@tanstack/react-query";
import { StrictMode, useEffect } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";
import { invalidateForJob } from "@/hooks/queries";
import { isApiError } from "@/services/http";
import { jobStore } from "@/services/jobs";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5_000,
      refetchOnWindowFocus: false,
      retry: (failureCount, error) => {
        // Don't retry client errors (404/422/...), do retry network blips.
        if (isApiError(error) && error.status >= 400 && error.status < 500) return false;
        return failureCount < 2;
      },
    },
  },
});

/** Connects the job WebSocket and invalidates affected queries when jobs change state. */
function JobEventsBridge() {
  const qc = useQueryClient();
  useEffect(() => {
    jobStore.connect();
    const off = jobStore.onJobUpdate((job, prev) => {
      const statusChanged = !prev || prev.status !== job.status;
      if (statusChanged) invalidateForJob(qc, job);
    });
    return () => {
      off();
      jobStore.disconnect();
    };
  }, [qc]);
  return null;
}

// Theme: dark by default; Settings may store "light".
try {
  const theme = localStorage.getItem("dv-theme");
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
} catch {
  /* storage unavailable */
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <JobEventsBridge />
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
