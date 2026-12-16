import { useEffect, useState } from "react";

interface CountUpProps {
  value: number;
  decimals?: number;
  durationMs?: number;
  suffix?: string;
  triggerKey?: number;
}

export function CountUp({
  value,
  decimals = 2,
  durationMs = 800,
  suffix = "",
  triggerKey = 0,
}: CountUpProps) {
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    let rafId = 0;
    const start = performance.now();
    setDisplay(0);

    const tick = (now: number) => {
      const progress = Math.min((now - start) / durationMs, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(value * eased);
      if (progress < 1) {
        rafId = requestAnimationFrame(tick);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [value, durationMs, triggerKey]);

  return (
    <span>
      {display.toFixed(decimals)}
      {suffix}
    </span>
  );
}
