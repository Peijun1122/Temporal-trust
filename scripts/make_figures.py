"""Figures from an analysis summary (display only; never changes an analysis number).

  python scripts/make_figures.py --summary <out>/summary.json --out DIR [--no-png]

alpha_star_panel.csv (bin, rho, lambda, alpha_star, detector): per PE6 detector and bin of total rho over the lag, the
mean rho of the bin, the binned pull slope lambda(rho) and the ideal stale-frame weight alpha*(rho) of p11.ep_pe6
(E19: alpha* beside lambda(rho) as a display of PE6). alpha_star_panel.png is drawn when matplotlib imports. Files are
written through p11.guard and never overwritten.
"""
import argparse
import io
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p11 import guard  # noqa: E402


def _pe6(summary):
    """The PE6 result in a summary (summary['endpoints']['PE6'], summary['results']['PE6'] or summary['PE6'])."""
    for key in ("endpoints", "results"):
        block = summary.get(key)
        if isinstance(block, dict) and isinstance(block.get("PE6"), dict):
            return block["PE6"]
    if isinstance(summary.get("PE6"), dict):
        return summary["PE6"]
    if summary.get("id") == "PE6":
        return summary
    return None


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x


def panel_rows(pe6):
    """[(bin, rho, lambda, alpha_star, detector)] from the detectors' detail['alpha_star']."""
    rows = []
    for det, d in sorted((pe6.get("detectors") or {}).items()):
        a = ((d or {}).get("detail") or {}).get("alpha_star")
        if not a:
            continue
        for i, b in enumerate(a.get("bin", [])):
            rows.append((int(b), _num(a["x"][i]), _num(a["lambda"][i]), _num(a["alpha_star"][i]), str(det)))
    return rows


def _fmt(x):
    return "" if not math.isfinite(x) else "{:.6g}".format(x)


def write_csv(rows, path):
    lines = ["bin,rho,lambda,alpha_star,detector"]
    for b, rho, lam, a, det in rows:
        lines.append("{},{},{},{},{}".format(b, _fmt(rho), _fmt(lam), _fmt(a), det))
    return guard.atomic_write_text(path, "\n".join(lines) + "\n")


def write_png(rows, path):
    """Draw lambda(rho) and alpha*(rho) per detector; returns the path or None when matplotlib is absent."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    p = guard.check_write(path)
    dets = sorted(set(r[4] for r in rows))
    fig, axes = plt.subplots(1, max(len(dets), 1), figsize=(4.2 * max(len(dets), 1), 3.4), squeeze=False)
    for ax, det in zip(axes[0], dets):
        rr = sorted((r for r in rows if r[4] == det and math.isfinite(r[1])), key=lambda r: r[1])
        x = [r[1] for r in rr]
        ax.plot(x, [r[2] for r in rr], "o-", color="#1f4e79", label="lambda(rho)")
        ax.plot(x, [r[3] for r in rr], "s--", color="#b5651d", label="alpha*(rho)")
        ax.plot(x, [2 * r[3] for r in rr], ":", color="#b5651d", label="2 alpha*(rho)")
        ax.set_xscale("log")
        ax.set_xlabel("total rho over the lag")
        ax.set_title(det)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = os.path.join(os.path.dirname(p), ".{}.{}.tmp".format(os.path.basename(p), os.getpid()))
    with open(tmp, "wb") as fh:
        fh.write(buf.getvalue())
    try:
        os.link(tmp, p)
    except FileExistsError:
        os.remove(tmp)
        raise guard.GuardError("refusing to overwrite existing file (written meanwhile): {}".format(p))
    except OSError:
        if os.path.exists(p):
            os.remove(tmp)
            raise guard.GuardError("refusing to overwrite existing file (written meanwhile): {}".format(p))
        os.replace(tmp, p)
        return p
    os.remove(tmp)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", required=True, help="summary.json of scripts/analyze.py")
    ap.add_argument("--out", required=True, help="output folder (under P11_ROOT on the server)")
    ap.add_argument("--no-png", action="store_true", help="write the CSV only")
    a = ap.parse_args(argv)
    with open(a.summary, encoding="utf-8") as fh:
        summary = json.load(fh)
    pe6 = _pe6(summary)
    if pe6 is None:
        print("[!] no PE6 result in {}".format(a.summary))
        return 2
    rows = panel_rows(pe6)
    if not rows:
        print("[!] the PE6 result holds no alpha-star panel")
        return 2
    guard.makedirs(a.out)
    p = write_csv(rows, os.path.join(a.out, "alpha_star_panel.csv"))
    print("wrote {} ({} rows)".format(p, len(rows)))
    if not a.no_png:
        q = write_png(rows, os.path.join(a.out, "alpha_star_panel.png"))
        print("wrote {}".format(q) if q else "matplotlib not available: PNG skipped")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except guard.GuardError as e:
        print("[!] {}".format(e))
        sys.exit(3)
