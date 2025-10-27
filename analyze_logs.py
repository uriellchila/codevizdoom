# analyze_logs.py
import re, sys, csv, statistics as stats
from pathlib import Path

PATTERN = re.compile(r"\[Eval\].*?step=(\d+).*?mean_ret=([\-0-9\.]+)", re.IGNORECASE)

def parse_log(path):
    steps, rets = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = PATTERN.search(line)
        if m:
            steps.append(int(m.group(1)))
            rets.append(float(m.group(2)))
    return steps, rets

def summarize(name, steps, rets):
    if not rets:
        return {
            "run": name, "n_evals": 0, "last_step": None, "last_ret": None,
            "mean": None, "median": None, "max": None, "min": None
        }
    return {
        "run": name,
        "n_evals": len(rets),
        "last_step": steps[-1],
        "last_ret": rets[-1],
        "mean": round(stats.mean(rets), 2),
        "median": round(stats.median(rets), 2),
        "max": round(max(rets), 2),
        "min": round(min(rets), 2),
    }

def main():
    if len(sys.argv) < 3:
        print("Uso: python analyze_logs.py logs\\dqn_uniform.txt logs\\dqn_per.txt [salida.csv]")
        sys.exit(1)

    out_csv = sys.argv[3] if len(sys.argv) > 3 else "logs\\summary.csv"
    rows = []
    for path in sys.argv[1:3]:
        name = Path(path).stem
        steps, rets = parse_log(path)
        rows.append(summarize(name, steps, rets))

    # Mostrar resumen en consola
    print("\n=== RESUMEN ===")
    for r in rows:
        print(f"{r['run']}: n_evals={r['n_evals']}, last_step={r['last_step']}, "
              f"last_ret={r['last_ret']}, mean={r['mean']}, median={r['median']}, "
              f"max={r['max']}, min={r['min']}")

    # Guardar CSV
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Comparación rápida
    if all(r["mean"] is not None for r in rows):
        # asumiendo orden: [uniform, per]
        base, per = rows
        diff_last = (per["last_ret"] or 0) - (base["last_ret"] or 0)
        diff_mean = (per["mean"] or 0) - (base["mean"] or 0)
        print("\n=== COMPARACIÓN PER - UNIFORME ===")
        print(f"Diferencia en último mean_ret: {diff_last:+.2f}")
        print(f"Diferencia en mean de evals   : {diff_mean:+.2f}")
        if diff_mean > 0:
            print("→ PER muestra mejor rendimiento promedio en estas evaluaciones.")
        elif diff_mean < 0:
            print("→ PER rinde peor en promedio en estas evaluaciones.")
        else:
            print("→ Rendimiento promedio empatado en estas evaluaciones.")

if __name__ == "__main__":
    main()
