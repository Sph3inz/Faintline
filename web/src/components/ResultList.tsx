import { useEffect, useRef, useState } from "react";
import { sigma, title, type Found } from "../lib/data";
import { count, dot } from "./shared";

export function ResultList({
  list,
  active,
  onOpen,
  onHover,
}: {
  list: Found[];
  active: Found | null;
  onOpen: (f: Found) => void;
  onHover: (f: Found | null) => void;
}) {
  const [n, setN] = useState(60),
    here = useRef<HTMLButtonElement>(null);
  useEffect(() => setN(60), [list]);
  useEffect(() => {
    here.current?.scrollIntoView({ block: "nearest" });
  }, [active]);
  const top = Math.max(...list.slice(0, n).map((f) => f.z));
  return (
    <section className="list glass panel" aria-label="Results">
      <ol onMouseLeave={() => onHover(null)}>
        {list.slice(0, n).map((f) => (
          <li key={f.id}>
            <button
              ref={active?.id === f.id ? here : null}
              aria-current={active?.id === f.id}
              onClick={() => onOpen(f)}
              onMouseEnter={() => onHover(f)}
              onFocus={() => onHover(f)}
            >
              <i className={`dot ${dot(f)}`} />
              <span>
                {title(f)}
                <small>
                  {f.mag.toFixed(1)} mag, {f.au.toFixed(0)} AU
                </small>
              </span>
              <span className="strength">
                <b className="mono">{sigma(f.z)}</b>
                <em>
                  <u style={{ width: `${(f.z / top) * 100}%` }} />
                </em>
              </span>
            </button>
          </li>
        ))}
      </ol>
      {list.length > n && (
        <button className="link more" onClick={() => setN(n + 120)}>
          Show more of {count(list.length)}
        </button>
      )}
    </section>
  );
}
