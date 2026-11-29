#!/usr/bin/env python3
"""Build 4 pure Apple Silicon-only SVG charts (M3 Ultra 256GB vs M4 Max 128GB vs M5 Max 128GB, zero NVIDIA).

Output goes to social/apple-only/ so it stays cleanly separated from the 7-machine side-by-side charts.
"""

from __future__ import annotations

from pathlib import Path

from charts import BarPanel, BarRow, Caption, LinePanel, LinePoint, LineSeries, bar_panels, line_panel
from svg import DARK, Theme

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "social" / "apple-only"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_dark(name: str, svg: str) -> None:
    out = OUT_DIR / f"{name}.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"Wrote {out.name}")


def chart_01_speed(theme: Theme) -> str:
    panel = LinePanel(
        title="Decode throughput across context (Q4_K_XL, Metal)",
        x_min=512,
        x_max=131072,
        y_min=0,
        y_max=45,
        x_ticks=[(512, "512"), (8192, "8K"), (32768, "32K"), (131072, "128K")],
        y_ticks=[(0, "0"), (15, "15"), (30, "30"), (45, "45")],
        series=[
            LineSeries(
                label="M5 Max 128GB (Metal)",
                series="magenta",
                points=[
                    LinePoint(512, 38.89, "512", "38.9"),
                    LinePoint(8192, 36.26, "8K", "36.3"),
                    LinePoint(32768, 30.17, "32K", "30.2"),
                    LinePoint(131072, 21.15, "128K", "21.2"),
                ],
            ),
            LineSeries(
                label="M4 Max 128GB (Metal)",
                series="aqua",
                points=[
                    LinePoint(512, 33.0, "512", "33.0"),
                    LinePoint(8192, 30.3, "8K", "30.3"),
                    LinePoint(32768, 26.1, "32K", "26.1"),
                    LinePoint(131072, 18.4, "128K", "18.4"),
                ],
            ),
            LineSeries(
                label="M3 Ultra 256GB (Metal)",
                series="orange",
                points=[
                    LinePoint(512, 27.86, "512", "27.9"),
                    LinePoint(8192, 26.41, "8K", "26.4"),
                    LinePoint(32768, 24.90, "32K", "24.9"),
                    LinePoint(131072, 21.04, "128K", "21.0"),
                ],
            ),
        ],
        x_label="Prompt context length (tokens, log scale)",
        y_label="Decode throughput (tok/s)",
        log_x=True,
        log_y=False,
    )
    caption = Caption(
        title="Apple Silicon Metal: M5 Max vs M4 Max vs M3 Ultra decode speed (512 to 128K)",
        subtitle=("Inkling-2-Mini Q4_K_XL on identical llama.cpp Metal harness (median of 3). M5 Max leads at every context length.",),
        footnotes=(
            "128K prefill TTFT: M3 Ultra 935.4 s (140 tok/s) vs M5 Max 1,019.7 s (128 tok/s) vs M4 Max 1,442.9 s (90.6 tok/s).",
            "8K prefill: M5 Max 525.9 tok/s (+32% vs M3 Ultra 399, +65% vs M4 Max 318.5). Reasoning_effort=none still emits ~98% reasoning tokens.",
        ),
    )
    return line_panel(caption, panel, theme)


def chart_02_precision(theme: Theme) -> str:
    p512 = BarPanel(
        title="Precision ladder @512 (M5 Max leads all 4 quants)",
        rows=[
            BarRow("M5 Max · IQ4_NL", 40.24, "40.2 tok/s", "magenta", "top of 3 Macs"),
            BarRow("M5 Max · Q4_K_XL", 37.54, "37.5 tok/s", "magenta", "+15% vs M4"),
            BarRow("M4 Max · IQ4_NL", 35.23, "35.2 tok/s", "aqua", "fastest M4"),
            BarRow("M5 Max · Q8_K_XL", 34.82, "34.8 tok/s", "magenta", "+18% vs M4"),
            BarRow("M4 Max · Q4_K_XL", 32.57, "32.6 tok/s", "aqua", "+17% vs M3U"),
            BarRow("M3 Ultra · IQ4_NL", 30.19, "30.2 tok/s", "orange", "fastest M3U"),
            BarRow("M5 Max · BF16", 29.90, "29.9 tok/s", "magenta", "+17% vs M3U"),
            BarRow("M4 Max · Q8_K_XL", 29.63, "29.6 tok/s", "aqua", "+12% vs M3U"),
            BarRow("M3 Ultra · Q4_K_XL", 27.89, "27.9 tok/s", "orange", "baseline"),
            BarRow("M3 Ultra · Q8_K_XL", 26.50, "26.5 tok/s", "orange", "—"),
            BarRow("M4 Max · BF16", 26.47, "26.5 tok/s", "aqua", "full precision"),
            BarRow("M3 Ultra · BF16", 25.62, "25.6 tok/s", "orange", "full precision"),
        ],
    )
    p32k = BarPanel(
        title="Precision ladder @32K (M5 Max leads IQ4, Q8 & BF16)",
        rows=[
            BarRow("M5 Max · IQ4_NL", 34.03, "34.0 tok/s", "magenta", "+23% vs M4"),
            BarRow("M4 Max · IQ4_NL", 27.64, "27.6 tok/s", "aqua", "+3.5% vs M3U"),
            BarRow("M5 Max · Q8_K_XL", 27.61, "27.6 tok/s", "magenta", "+15% vs M3U"),
            BarRow("M3 Ultra · IQ4_NL", 26.70, "26.7 tok/s", "orange", "fastest M3U"),
            BarRow("M4 Max · Q4_K_XL", 26.03, "26.0 tok/s", "aqua", "edges M5 B*"),
            BarRow("M5 Max · Q4_K_XL*", 26.00, "26.0 tok/s", "magenta", "Track A: 30.2"),
            BarRow("M3 Ultra · Q4_K_XL", 24.97, "25.0 tok/s", "orange", "baseline"),
            BarRow("M3 Ultra · Q8_K_XL", 23.95, "24.0 tok/s", "orange", "—"),
            BarRow("M5 Max · BF16", 23.90, "23.9 tok/s", "magenta", "+16% vs M4"),
            BarRow("M4 Max · Q8_K_XL", 23.72, "23.7 tok/s", "aqua", "—"),
            BarRow("M3 Ultra · BF16", 23.13, "23.1 tok/s", "orange", "+12% vs M4"),
            BarRow("M4 Max · BF16", 20.64, "20.6 tok/s", "aqua", "—"),
        ],
    )
    caption = Caption(
        title="Apple Silicon precision ladder: IQ4_NL, Q4_K_XL, Q8_K_XL, and full BF16",
        subtitle=("Identical GGUF weights on llama.cpp Metal (median of 3). M5 Max hits 40.2 tok/s on IQ4_NL and 29.9 tok/s in full BF16.",),
        footnotes=(
            "*M5 Max Track B Q4_K_XL @32K runs were [25.57, 26.00, 31.45] (median 26.0); Track A Q4_K_XL @32K median was 30.17 tok/s.",
            "Short prefill @512 (Track B): M5 Max 741–805 tok/s (+28–48% vs M3U 544–579, +49–71% vs M4 471–496). Full 52.2 GB BF16 fits on all 3 Macs.",
        ),
    )
    return bar_panels(caption, [p512, p32k], theme, columns=2)


def chart_03_concurrency(theme: Theme) -> str:
    conc = BarPanel(
        title="Concurrency scaling (1 → 64 parallel streams, 0 failures on all 3 Macs)",
        rows=[
            BarRow("M5 Max · 64× streams", 304.77, "304.8 tok/s", "magenta", "8.1× scaling"),
            BarRow("M3 Ultra · 64× streams", 278.01, "278.0 tok/s", "orange", "10.1× scaling"),
            BarRow("M4 Max · 64× streams", 264.10, "264.1 tok/s", "aqua", "8.4× scaling"),
            BarRow("M3 Ultra · 16× streams", 132.57, "132.6 tok/s", "orange", "leads 16×"),
            BarRow("M4 Max · 16× streams", 100.45, "100.5 tok/s", "aqua", "—"),
            BarRow("M5 Max · 16× streams*", 98.19, "98.2 tok/s", "magenta", "run 1: 134.5"),
            BarRow("M5 Max · 4× streams", 95.05, "95.1 tok/s", "magenta", "+33% vs M4/M3U"),
            BarRow("M4 Max · 4× streams", 71.41, "71.4 tok/s", "aqua", "tie w/ M3U"),
            BarRow("M3 Ultra · 4× streams", 70.97, "71.0 tok/s", "orange", "tie w/ M4"),
            BarRow("M5 Max · 1× stream", 37.40, "37.4 tok/s", "magenta", "+18% vs M4"),
            BarRow("M4 Max · 1× stream", 31.57, "31.6 tok/s", "aqua", "+15% vs M3U"),
            BarRow("M3 Ultra · 1× stream", 27.54, "27.5 tok/s", "orange", "baseline"),
        ],
    )
    caption = Caption(
        title="Apple Silicon concurrency scaling: M5 Max vs M4 Max vs M3 Ultra (1 to 64 streams)",
        subtitle=("Q4_K_XL on llama.cpp Metal, on-box local HTTP load generator. M5 Max hits 304.8 tok/s at 64× with 0 failed workers.",),
        footnotes=(
            "*M5 Max 16× runs were [134.45, 95.48, 98.19] (median 98.2). Track E uses an identical 512-char prompt (warm median).",
            "30-min soak thermals = pmset nominal on all 3 Macs (M4 Max 27.3, M3 Ultra 24.4 tok/s; M5 Max soak used M6 30s-poll cadence, non-comparable).",
        ),
    )
    return bar_panels(caption, [conc], theme, columns=1, axis_label="Aggregate output throughput (tok/s)")


def chart_04_dspark_1m(theme: Theme) -> str:
    dspark = BarPanel(
        title="DSpark speculative decoding on Metal (ctx 512, Unsloth b12588-mix)",
        rows=[
            BarRow("M5 Max · DSpark OFF", 37.60, "37.6 tok/s", "magenta", "baseline"),
            BarRow("M5 Max · DSpark ON", 17.74, "17.7 tok/s", "red", "0.47× (6.7% acc)"),
            BarRow("M4 Max · DSpark OFF", 32.55, "32.6 tok/s", "aqua", "baseline"),
            BarRow("M4 Max · DSpark ON", 18.50, "18.5 tok/s", "red", "0.57× (10.1% acc)"),
            BarRow("M3 Ultra · DSpark OFF", 27.68, "27.7 tok/s", "orange", "baseline"),
            BarRow("M3 Ultra · DSpark ON", 16.00, "16.0 tok/s", "red", "0.58× (7.1% acc)"),
        ],
    )
    prefill = BarPanel(
        title="Long-context prefill (tok/s: 8K and 128K)",
        rows=[
            BarRow("M5 Max · 8K prefill", 525.88, "525.9 tok/s", "magenta", "+65% vs M4"),
            BarRow("M3 Ultra · 8K prefill", 399.0, "399.0 tok/s", "orange", "+25% vs M4"),
            BarRow("M4 Max · 8K prefill", 318.5, "318.5 tok/s", "aqua", "baseline"),
            BarRow("M3 Ultra · 128K prefill", 140.0, "140.0 tok/s", "orange", "935 s TTFT"),
            BarRow("M5 Max · 128K prefill", 128.18, "128.2 tok/s", "magenta", "1,020 s TTFT"),
            BarRow("M4 Max · 128K prefill", 90.6, "90.6 tok/s", "aqua", "1,443 s TTFT"),
        ],
    )
    caption = Caption(
        title="Apple Silicon DSpark speculative decoding and long-context prefill",
        subtitle=("DSpark GGUF drafter hurts decode on all 3 Macs (0.47×–0.58×); M5 Max leaps ahead in 8K prefill while M3 Ultra edges 128K.",),
        footnotes=(
            "1M context (1,047,040 tok) completed cleanly with 0 OOM on M3 Ultra (~12.5 h/run, 23.1 tok/s prefill, 5.6 decode) and M4 Max (18.2–28.2 h/run, 15.9 / 3.1).",
            "M5 Max was capped at 262K (1M not run; all tracks through 262K verified PASS). Eval sanity (Track C): M5 Max 83.3%, M3 Ultra 83.3%, M4 Max 80.0%.",
        ),
    )
    return bar_panels(caption, [dspark, prefill], theme, columns=2)


def main() -> None:
    write_dark("apple-01-speed-ladder-dark", chart_01_speed(DARK))
    write_dark("apple-02-precision-ladder-dark", chart_02_precision(DARK))
    write_dark("apple-03-concurrency-and-soak-dark", chart_03_concurrency(DARK))
    write_dark("apple-04-dspark-and-1m-dark", chart_04_dspark_1m(DARK))


if __name__ == "__main__":
    main()
