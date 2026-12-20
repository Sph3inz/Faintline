/** Wires the question, the 3D view (scene/) and the panels (components/). */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { load, sigma, stacks, STEPS, title, type Data, type Found, type Stacks } from "./lib/data";
import { read, run, similar, type Reading } from "./lib/search";
import { Space } from "./scene/Space";
import { AskCard } from "./components/AskCard";
import { Benchmark } from "./components/Benchmark";
import { ColourKey } from "./components/ColourKey";
import { Evidence } from "./components/Evidence";
import { QueryBar } from "./components/QueryBar";
import { ReplayBar } from "./components/ReplayBar";
import { ResultList } from "./components/ResultList";

const SECONDS = 5; // one full replay of the 25 days
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export function App() {
  const box = useRef<HTMLDivElement>(null),
    space = useRef<Space | null>(null),
    request = useRef(0);
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState("");
  const [reading, setReading] = useState<Reading | null>(null);
  const [like, setLike] = useState<Found | null>(null);
  const [open, setOpen] = useState<Found | null>(null);
  const [proof, setProof] = useState<Stacks | null>(null);
  const [step, setStep] = useState(STEPS);
  const [playing, setPlaying] = useState(false);
  const [bench, setBench] = useState(false);
  const [tip, setTip] = useState<{ f: Found; x: number; y: number } | null>(null);

  useEffect(() => {
    let s: Space;
    try {
      s = new Space(box.current!);
    } catch {
      setError("This page needs 3D graphics (WebGL), and this browser could not start them.");
      return;
    }
    space.current = s;
    if (import.meta.env.DEV) Object.assign(window, { space: s });
    load()
      .then((d) => (setData(d), s.setData(d)))
      .catch((e: Error) => setError(e.message));
    return () => {
      s.dispose();
      space.current = null;
    };
  }, []);

  const all = useMemo(() => data?.found ?? [], [data]);
  const list = useMemo(
    () => (like ? similar(like, all) : reading?.understood ? run(reading, all) : reading ? [] : null),
    [reading, like, all],
  );
  useEffect(() => space.current?.show(list), [list]);

  const pick = useCallback((f: Found) => {
    const id = ++request.current,
      s = stacks(f);
    setBench(false);
    setTip(null);
    setOpen(f);
    setProof(null);
    setPlaying(false);
    setStep(0);
    setError("");
    space.current
      ?.open(f, s)
      .then(async () => {
        const p = await s;
        if (id !== request.current) return;
        setProof(p);
        if (calm()) setStep(STEPS);
        else setPlaying(true);
      })
      .catch((e: Error) => {
        if (id !== request.current) return;
        setError(e.message);
        setOpen(null);
        space.current?.home();
      });
  }, []);
  const close = useCallback(() => {
    request.current++;
    setOpen(null);
    setProof(null);
    setPlaying(false);
    space.current?.home();
  }, []);
  const ask = useCallback(
    (q: string) => {
      setLike(null);
      setReading(read(q, all));
      if (open) close();
    },
    [all, open, close],
  );
  const home = useCallback(() => {
    setReading(null);
    setLike(null);
    close();
  }, [close]);

  useEffect(() => {
    if (!space.current) return;
    space.current.onPick = pick;
    space.current.onHover = (f, x, y) => setTip(f ? { f, x, y } : null);
  }, [pick, data]);
  useEffect(() => {
    if (proof) space.current?.setStep(step);
  }, [step, proof]);
  useEffect(() => {
    if (!playing) return;
    let raf = 0,
      last = performance.now();
    const tick = (now: number) => {
      const d = ((now - last) / 1000) * (STEPS / SECONDS);
      last = now;
      setStep((s) => Math.min(STEPS, s + d));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);
  useEffect(() => {
    if (step >= STEPS && playing) setPlaying(false);
  }, [step, playing]);
  const play = useCallback((on: boolean) => {
    if (on) setStep((s) => (s >= STEPS ? 0 : s));
    setPlaying(on);
  }, []);

  const listed = !!reading || !!like,
    panel = !!open || bench;
  useEffect(() => {
    const fit = () => {
      const wide = innerWidth > 1180,
        mid = innerWidth > 760;
      space.current?.inset(
        listed && (wide || (mid && !panel)) ? 346 : 0,
        panel && mid ? 386 : 0,
        panel && !mid ? innerHeight * 0.44 + 80 : 0,
      );
    };
    fit();
    addEventListener("resize", fit);
    return () => removeEventListener("resize", fit);
  }, [listed, panel]);
  const shown = list ?? all,
    at = open ? shown.findIndex((f) => f.id === open.id) : -1;
  const go = useCallback(
    (d: number) => {
      const n = shown.length;
      if (n && open) pick(shown[(Math.max(at, 0) + d + n) % n]!);
    },
    [shown, at, open, pick],
  );
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.tagName === "INPUT") return;
      if (e.key === "Escape") {
        if (bench) setBench(false);
        else if (open) close();
        else home();
      }
      if (open && e.key === "ArrowRight") go(1);
      if (open && e.key === "ArrowLeft") go(-1);
      if (open && e.key === " " && el.tagName !== "BUTTON") {
        e.preventDefault();
        play(!playing);
      }
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, [bench, open, close, home, go, play, playing]);

  const field = open ? data!.fields.find((q) => q.ccd === open.ccd)! : null;
  const rules = (r: Reading["rules"]) => {
    if (!reading) return;
    if (!r.length && reading.sort === "strongest") home();
    else setReading({ ...reading, rules: r, understood: true });
  };
  return (
    <>
      <div
        className="stage"
        ref={box}
        role="application"
        aria-label="The Solar System in 3D, with every object the model found. Use the result list to choose one with the keyboard."
      />
      <h1 className="sr">Faintline: distant worlds found in TESS images</h1>
      <AskCard
        hidden={!!reading || !!like || !!open || bench}
        data={data}
        onAsk={ask}
        onSurprise={() => pick(all[Math.floor(Math.random() * all.length)]!)}
      />
      <div className={`brand panel ${listed || panel ? "hidden" : ""}`} aria-hidden="true">
        <svg viewBox="0 0 120 34">
          <path className="line" d="M0 13H120" />
          <path d="M0 28l7-3 6 4 8-5 7 4 8-3 6 3 6-1 5-25 6 26 7-3 8 4 7-5 8 4 7-3 8 4 8-3 8 2" />
        </svg>
        <b>Faintline</b>
        <span>Distant worlds too faint to see in any single NASA image, found by a learned model</span>
      </div>
      {(reading || like) && (
        <div className={`side ${open ? "behind" : ""}`}>
          <QueryBar reading={reading} like={like} total={list!.length} onAsk={ask} onHome={home} onRules={rules} />
          {(reading?.understood || like) && list!.length > 0 && (
            <ResultList list={list!} active={open} onOpen={pick} onHover={(f) => space.current?.mark(f)} />
          )}
        </div>
      )}
      {!open && !bench && data && <ColourKey />}
      {open && (
        <Evidence
          f={open}
          field={field!}
          proof={proof}
          step={step}
          place={at >= 0 ? `${at + 1} of ${shown.length}` : ""}
          onGo={go}
          onClose={close}
          onSimilar={() => {
            const f = open;
            setReading(null);
            setLike(f);
            close();
          }}
        />
      )}
      {open && proof && (
        <ReplayBar
          proof={proof}
          step={step}
          playing={playing}
          days={field!.days}
          onStep={(s) => {
            setPlaying(false);
            setStep(s);
          }}
          onPlay={play}
        />
      )}
      {bench && data && <Benchmark data={data} onClose={() => setBench(false)} />}
      {!open && !bench && data && (
        <nav className="top">
          <button className="chip" onClick={() => setBench(true)}>
            How good is this?
          </button>
        </nav>
      )}
      {tip && !open && (
        <div className="tip glass" style={{ left: tip.x + 14, top: tip.y + 14 }}>
          <b>{title(tip.f)}</b> {tip.f.au.toFixed(0)} AU away, {sigma(tip.f.z)}
        </div>
      )}
      {!data && !error && <p className="loading">Loading the detections</p>}
      {error && (
        <div className="toast glass" role="alert">
          {error}
          <button className="x" aria-label="Dismiss" onClick={() => setError("")}>
            ×
          </button>
        </div>
      )}
    </>
  );
}
