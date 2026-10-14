"use client";

import { useEffect, useState } from "react";
import { api, type SelfCheck } from "@/lib/api";

const DOT: Record<string, string> = { ok: "bg-emerald-600", warn: "bg-amber-500", error: "bg-red-700" };

// What works on this machine right now (LLM, ComfyUI, models, GPU, LoRA tools), from GET /api/selfcheck.
// Collapsed to one line when everything is fine; expands to show hints for anything degraded.
export default function SelfCheckBanner() {
  const [report, setReport] = useState<SelfCheck | null>(null);
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    api
      .selfcheck()
      .then(setReport)
      .catch(() => setFailed(true));
  }, []);

  if (failed) {
    return (
      <div className="border-b-2 border-ink bg-red-50 px-4 py-1.5 text-center text-xs">
        Backend not reachable. Start it with <code>python scripts/tasks.py backend</code>.
      </div>
    );
  }
  if (!report) return null;
  const llm = report.items.find((i) => i.name === "LLM");
  const img = report.items.find((i) => i.name === "Image model");
  const gpu = report.items.find((i) => i.name === "GPU");
  const problems = report.items.filter((i) => i.status !== "ok");
  const tone = report.status === "error" ? "bg-red-50" : report.status === "warn" ? "bg-amber-50" : "bg-emerald-50";

  return (
    <div className={`border-b-2 border-ink ${tone} text-xs`}>
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="mx-auto flex w-full max-w-6xl flex-wrap items-center gap-x-4 gap-y-1 px-4 py-1.5 text-left"
        aria-expanded={open}
      >
        <span className="font-bold">System check</span>
        {[llm, img, gpu].map(
          (i) =>
            i && (
              <span key={i.name} className="flex items-center gap-1.5">
                <span className={`inline-block h-2 w-2 rounded-full ${DOT[i.status]}`} />
                {i.name}: {i.detail}
              </span>
            ),
        )}
        <span className="ml-auto underline">{problems.length ? `${problems.length} to check` : "all ok"} {open ? "▴" : "▾"}</span>
      </button>
      {open && (
        <ul className="mx-auto grid max-w-6xl gap-1 px-4 pb-2 sm:grid-cols-2">
          {report.items.map((i) => (
            <li key={i.name} className="flex items-start gap-1.5">
              <span className={`mt-1 inline-block h-2 w-2 shrink-0 rounded-full ${DOT[i.status]}`} />
              <span>
                <b>{i.name}</b>: {i.detail}
                {i.hint && i.status !== "ok" && <span className="text-ink/60"> · {i.hint}</span>}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
