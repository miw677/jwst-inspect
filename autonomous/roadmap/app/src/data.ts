import { useEffect, useState } from "react";

/** Fetches a JSON file beside the page, re-reads it on an interval, and keeps the last good copy on failure. */
declare global { interface Window { __SEED__?: Record<string, unknown> } }

/** A single-file build seeds the data inline so the page also works opened straight from disk. */
function seeded<T>(path: string): T | null {
  const seed = typeof window !== "undefined" ? window.__SEED__ : undefined;
  return seed && path in seed ? (seed[path] as T) : null;
}

export function useJson<T>(path: string, intervalMs: number): { data: T | null; readAt: Date | null; error: boolean } {
  const [data, setData] = useState<T | null>(() => seeded<T>(path));
  const [readAt, setReadAt] = useState<Date | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let alive = true;
    const read = () => fetch(path, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((j: T) => { if (alive) { setData(j); setReadAt(new Date()); setError(false); } })
      .catch(() => { if (alive) setError(true); });
    read();
    const id = intervalMs > 0 ? window.setInterval(read, intervalMs) : 0;
    return () => { alive = false; if (id) window.clearInterval(id); };
  }, [path, intervalMs]);
  return { data, readAt, error };
}

export const reducedMotion = (): boolean => !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
