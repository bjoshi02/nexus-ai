"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";

export function BackendStatus() {
  const [status, setStatus] = useState<
    "checking" | "online" | "offline"
  >("checking");

  useEffect(() => {
    let mounted = true;

    async function checkHealth() {
      try {
        const response = await api.health(
          AbortSignal.timeout(5000),
        );

        if (mounted) {
          setStatus(
            response.status === "UP"
              ? "online"
              : "offline",
          );
        }
      } catch {
        if (mounted) setStatus("offline");
      }
    }

    void checkHealth();

    const interval = setInterval(checkHealth, 30000);

    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  return (
    <div className="flex items-center gap-2 text-xs text-muted">
      <span
        className={`h-2 w-2 rounded-full ${
          status === "online"
            ? "bg-emerald-500"
            : status === "offline"
              ? "bg-red-500"
              : "animate-pulse bg-amber-500"
        }`}
      />

      {status === "online"
        ? "Backend connected"
        : status === "offline"
          ? "Backend unavailable"
          : "Connecting..."}
    </div>
  );
}