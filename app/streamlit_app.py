"""Synth Detective demo.

    streamlit run app/streamlit_app.py

The main page runs the four search methods one after another on one target
and shows them side by side while they run. The sidebar switches to the
Uncertainty, Presets and Results pages (see `other_pages.py`).

Every element of the main page is drawn once, in its final size, before a
search starts. While a method runs only the contents of `st.empty()`
placeholders are replaced, with pictures of a fixed pixel size, so nothing
on the page moves.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synth_detective.losses import LOSS_NAMES  # noqa: E402
from synth_detective.params import PARAM_NAMES  # noqa: E402
from synth_detective.data import search_library, get_target, load_audio, DATA_DIR  # noqa: E402

from app.ui_helpers import (  # noqa: E402
    METHOD_LABELS, PARAM_TABLE_HEIGHT, get_synth, get_preview_synth, get_library, ground_truth, fm_mode_selector,
    wav_bytes, silence_wav, render_audio, spectrogram_png, waveform_png, blank_png, param_table,
)
from app.live_run import ComparisonRun, METHOD_KEYS  # noqa: E402
from app.other_pages import uncertainty_page, presets_page, results_page  # noqa: E402

st.set_page_config(page_title="Synth Detective", page_icon="🎛️", layout="wide")

UPDATE_INTERVAL = 0.2          # seconds between live redraws (5 per second)
COLUMN_IMAGE_WIDTH = 300       # px, every column spectrogram
TARGET_IMAGE_WIDTH = 420       # px, target waveform and spectrogram
CHART_HEIGHT = 280
CHART_DECADES = 200          # the log y-axis spans y_max / 200 .. y_max
TABLE_ROW = 35


# ================================================================== target picker
def set_target(audio, name: str, key: str):
    st.session_state["target_audio"] = audio
    st.session_state["target_name"] = name
    st.session_state["target_truth"] = ground_truth(name)
    st.session_state["target_key"] = key


def target_picker():
    """Compact library search plus upload. Sets the target in session state."""
    lib = get_library(st.session_state.setdefault("lib_version", 0))
    if lib.empty:
        st.warning("The library is empty. Run `python scripts/make_targets.py --n 1000` first.")
    families = sorted(f for f in lib["family"].unique() if f) if not lib.empty else []
    all_tags = sorted({t for ts in lib["tags"] for t in str(ts).split()}) if not lib.empty else []

    c1, c2, c3, c4, c5 = st.columns([3, 1.4, 1.4, 2, 2])
    query = c1.text_input("Search", placeholder="saw bright C4  ·  brass  ·  220hz  ·  synth_0042",
                          help="Every word must match the name, family, note or tags. '440hz' matches within a semitone.")
    sources = c2.multiselect("Source", ["synthetic", "nsynth", "clips"])
    fams = c3.multiselect("Family", families)
    pitch = c4.slider("Pitch range (MIDI)", 24, 96, (24, 96))
    tags = c5.multiselect("Tags", all_tags)

    hits = lib
    if not lib.empty:
        hits = search_library(lib, query=query, source=sources or None, family=fams or None,
                              pitch_range=None if pitch == (24, 96) else pitch, tags=tags or None)
    c_hits, c_up = st.columns([4, 1.6])
    with c_hits:
        st.caption(f"{len(hits)} samples match. Click a row to use it as the target.")
        sel = st.dataframe(hits[["name", "source", "family", "note", "pitch_hz", "brightness_hz", "tags"]],
                           width="stretch", height=TABLE_ROW * 4 + 3, hide_index=True,
                           on_select="rerun", selection_mode="single-row")
    with c_up:
        up = st.file_uploader("Or upload a sound", type=["wav", "flac", "ogg", "mp3"])
        align = st.checkbox("Onset-align and trim to 1 s", value=True)

    if up is not None and st.session_state.get("upload_id") != up.file_id:
        path = DATA_DIR / "clips" / up.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(up.getvalue())
        st.session_state["upload_id"] = up.file_id
        set_target(load_audio(path, align=align), Path(up.name).stem, f"upload:{up.file_id}")
        return

    rows = sel.selection.rows if sel and sel.selection else []
    row = hits.iloc[rows[0]] if rows else (hits.iloc[0] if not hits.empty and "target_key" not in st.session_state else None)
    if row is not None and st.session_state.get("target_key") != f"lib:{row['name']}":
        set_target(get_target(row, align=(row["source"] == "clips")), row["name"], f"lib:{row['name']}")


def target_area():
    """Audio player, waveform and spectrogram of the target in a fixed-height strip."""
    audio = st.session_state.get("target_audio")
    c1, c2, c3 = st.columns([1.2, 2, 2])
    with c1:
        if audio is None:
            st.markdown("**No target chosen**")
            st.audio(silence_wav(), format="audio/wav")
            st.caption("pick a library row or upload a sound")
        else:
            truth = st.session_state.get("target_truth")
            st.markdown(f"**Target: `{st.session_state['target_name']}`**")
            st.audio(wav_bytes(audio), format="audio/wav")
            st.caption("ground truth known" if truth is not None else "no ground truth")
    c2.image(blank_png("wave", "no target") if audio is None else waveform_png(audio), width=TARGET_IMAGE_WIDTH, caption="target waveform")
    c3.image(blank_png("spec", "no target") if audio is None else spectrogram_png(audio), width=TARGET_IMAGE_WIDTH, caption="target spectrogram")


# ================================================================== settings
def stop_current_run():
    run = st.session_state.get("run")
    if run is not None:
        run.stop = True


def settings_row() -> dict | None:
    """One row of settings and the Run / Stop buttons. Returns settings when Run was pressed."""
    run = st.session_state.get("run")
    running = run is not None and run.running
    has_target = "target_audio" in st.session_state
    c1, c2, c3, c4, c5, c6 = st.columns([1.4, 1.2, 1, 1.8, 0.9, 0.9], vertical_alignment="bottom")
    loss = c1.selectbox("Similarity measure", LOSS_NAMES, index=LOSS_NAMES.index("logmel"),
                        help="log mel has the widest pitch basin (see results/loss_surfaces.png)")
    budget = c2.number_input("Render budget", 200, 20000, 1500, step=100)
    seed = c3.number_input("Seed", 0, 9999, 0)
    pitch_seed = c4.toggle("Pitch-tracker seeding (methods 1-3)", value=False,
                           help="The fourth method is always seeded from the pitch tracker.")
    go = c5.button("▶ Run", type="primary", disabled=(not has_target) or running, width="stretch")
    c6.button("■ Stop", disabled=not running, on_click=stop_current_run, width="stretch",
              help="Ends the run after the method that is running now")
    if go:
        return {"loss": loss, "budget": int(budget), "seed": int(seed), "pitch_seed": bool(pitch_seed)}
    return None


# ================================================================== method columns
class MethodColumn:
    """The fixed placeholders of one method column."""

    def __init__(self, container, key: str, loss_name: str):
        self.key = key
        self.loss_name = loss_name
        with container:
            st.markdown(f"#### {METHOD_LABELS[key]}")
            self.status = st.empty()
            self.progress = st.empty()
            self.image = st.empty()
            self.metric = st.empty()
            self.audio = st.empty()
            self.params = st.empty()
        self.waiting()

    def _draw(self, status, frac, progress_text, png, loss_value, audio_bytes, params):
        self.status.markdown(status)
        self.progress.progress(min(max(frac, 0.0), 1.0), text=progress_text)
        self.image.image(png, width=COLUMN_IMAGE_WIDTH)
        self.metric.metric(f"best {self.loss_name}", "—" if loss_value is None else f"{loss_value:.4f}")
        self.audio.audio(audio_bytes, format="audio/wav")
        self.params.dataframe(param_table(params), hide_index=True, width="stretch", height=PARAM_TABLE_HEIGHT)

    def waiting(self, label="waiting"):
        self._draw(f"⏳ {label}", 0.0, "0 renders", blank_png("spec", label), None, silence_wav(), None)

    def live(self, run: ComparisonRun, preview_synth):
        """Replace only status, progress, spectrogram and loss. Audio and parameters wait for the end."""
        snap = run.live.get(self.key)
        self.status.markdown(f"▶ running · {run.elapsed(self.key):.1f} s")
        if snap is None:
            self.progress.progress(0.0, text=f"0 / {run.budget} renders")
            return
        png = spectrogram_png(render_audio(preview_synth, snap["params"]))
        self.progress.progress(min(snap["renders"] / run.budget, 1.0), text=f"{snap['renders']} / {run.budget} renders")
        self.image.image(png, width=COLUMN_IMAGE_WIDTH)
        self.metric.metric(f"best {self.loss_name}", f"{snap['loss']:.4f}")

    def final(self, run: ComparisonRun):
        r = run.results[self.key]
        self._draw(f"✅ done · {r['seconds']:.1f} s", 1.0, f"{r['renders']} / {run.budget} renders",
                   spectrogram_png(r["audio"]), r["loss"], wav_bytes(r["audio"]), r["params"])


def method_columns(loss_name: str) -> dict[str, MethodColumn]:
    cols = st.columns(len(METHOD_KEYS), gap="medium")
    return {key: MethodColumn(col, key, loss_name) for key, col in zip(METHOD_KEYS, cols)}


# ================================================================== shared chart and table
def loss_chart(run: ComparisonRun | None, loss_name: str, budget: int, y_max: float):
    rows = []
    if run is not None:
        for key in METHOD_KEYS:
            rows += [{"method": METHOD_LABELS[key], "renders": r, "loss": l} for r, l in run.history[key]]
    df = pd.DataFrame(rows, columns=["method", "renders", "loss"])
    return (
        alt.Chart(df)
        .mark_line(interpolate="step-after", clip=True)
        .encode(
            x=alt.X("renders:Q", scale=alt.Scale(domain=[0, budget]), title="renders"),
            y=alt.Y("loss:Q", scale=alt.Scale(type="log", domain=[y_max / CHART_DECADES, y_max]), title=f"best {loss_name} (log)"),
            color=alt.Color("method:N", sort=[METHOD_LABELS[k] for k in METHOD_KEYS], title=None,
                            legend=alt.Legend(orient="top")),
        )
        .properties(height=CHART_HEIGHT)
    )


def comparison_frame(run: ComparisonRun | None, has_truth: bool) -> pd.DataFrame:
    rows = []
    for key in METHOD_KEYS:
        r = run.results.get(key) if run is not None else None
        row = {"method": METHOD_LABELS[key], "status": run.status[key] if run else "waiting",
               "best loss": "", "renders": "", "seconds": ""}
        row.update({f"dist {n}": "" for n in LOSS_NAMES})
        if has_truth:
            row.update({"param error (0-1)": "", "pitch error (st)": ""})
        if r is not None:
            row.update({"best loss": round(r["loss"], 4), "renders": r["renders"], "seconds": round(r["seconds"], 1)})
            row.update({f"dist {n}": round(v, 4) for n, v in r["distances"].items()})
            if has_truth and "errors" in r:
                row.update({"param error (0-1)": round(r["err_mean"], 4), "pitch error (st)": round(r["err_pitch_semitones"], 2)})
        rows.append(row)
    return pd.DataFrame(rows)


def error_frame(run: ComparisonRun | None) -> pd.DataFrame:
    rows = []
    for key in METHOD_KEYS:
        r = run.results.get(key) if run is not None else None
        row = {"method": METHOD_LABELS[key]}
        row.update({n: (round(r["errors"][n], 3) if r and "errors" in r else "") for n in PARAM_NAMES})
        rows.append(row)
    return pd.DataFrame(rows)


class SharedPanels:
    """The loss chart and the comparison tables below the columns."""

    def __init__(self, loss_name: str, budget: int, has_truth: bool):
        self.loss_name, self.budget, self.has_truth = loss_name, budget, has_truth
        st.markdown("#### Best loss versus renders")
        self.chart = st.empty()
        st.markdown("#### Comparison")
        self.table = st.empty()
        self.errors = None
        if has_truth:
            st.caption("Per-parameter error in normalised units (ground truth from data/synthetic/params.csv)")
            self.errors = st.empty()
        self.update(None, y_max=1.0)

    def update(self, run: ComparisonRun | None, y_max: float | None = None):
        y_max = run.y_max if run is not None else (y_max or 1.0)
        self.chart.altair_chart(loss_chart(run, self.loss_name, self.budget, y_max), use_container_width=True)
        height = TABLE_ROW * (len(METHOD_KEYS) + 1) + 3
        self.table.dataframe(comparison_frame(run, self.has_truth), hide_index=True, width="stretch", height=height)
        if self.errors is not None:
            self.errors.dataframe(error_frame(run), hide_index=True, width="stretch", height=height)


# ================================================================== live updater
def draw_run_state(run: ComparisonRun, columns: dict[str, MethodColumn], panels: SharedPanels, preview_synth):
    """Draw whatever the run holds right now: finished, live or waiting per column."""
    for key, col in columns.items():
        if key in run.results:
            col.final(run)
        elif key == run.current:
            col.live(run, preview_synth)
        elif run.status[key] == "skipped":
            col.waiting("skipped")
    panels.update(run)


def follow_run(run: ComparisonRun, columns: dict[str, MethodColumn], panels: SharedPanels, preview_synth):
    """Poll the background run and replace placeholder contents, throttled by time."""
    finished = set(run.results)
    last = 0.0
    while run.running:
        now = time.time()
        if now - last >= UPDATE_INTERVAL:
            last = now
            for key in list(run.results):
                if key not in finished:
                    columns[key].final(run)
                    finished.add(key)
            if run.current is not None:
                columns[run.current].live(run, preview_synth)
            panels.update(run)
        time.sleep(0.03)
    draw_run_state(run, columns, panels, preview_synth)
    if run.error:
        st.error("The run stopped with an error:")
        st.code(run.error)
        return
    st.rerun()  # one redraw so the Run / Stop buttons leave their running state


# ================================================================== main page
def live_page():
    st.title("🎛️ Synth Detective")
    st.caption("Four ways of finding the synth parameters that reproduce a target sound, "
               "run one after another on the same target with the same render budget.")
    fm_mode = fm_mode_selector()
    target_picker()
    target_area()
    st.divider()
    settings = settings_row()

    if settings is not None:
        run = ComparisonRun(get_synth(fm_mode), st.session_state["target_audio"], st.session_state["target_name"],
                            st.session_state.get("target_truth"), **settings)
        run.fm_mode = fm_mode
        st.session_state["run"] = run
        run.start()
        st.rerun()  # redraw with the buttons in their running state before following the run

    run = st.session_state.get("run")
    loss_name = run.loss if run is not None else "logmel"
    budget = run.budget if run is not None else 1500
    has_truth = run.truth is not None if run is not None else st.session_state.get("target_truth") is not None
    if run is not None:
        st.caption(f"Run on `{run.target_name}` · {run.loss} · budget {run.budget} · seed {run.seed}"
                   + f" · FM {getattr(run, 'fm_mode', 'legacy')}"
                   + (" · pitch seeding on" if run.pitch_seed else ""))
    else:
        st.caption("No run yet. Choose a target and press Run.")
    columns = method_columns(loss_name)
    st.divider()
    panels = SharedPanels(loss_name, budget, has_truth)

    if run is None:
        return
    preview_synth = get_preview_synth(getattr(run, 'fm_mode', 'legacy'))
    draw_run_state(run, columns, panels, preview_synth)
    if run.running:
        follow_run(run, columns, panels, preview_synth)


pages = [
    st.Page(live_page, title="Live comparison", icon="🎛️", default=True),
    st.Page(uncertainty_page, title="Uncertainty", icon="📊", url_path="uncertainty"),
    st.Page(presets_page, title="Presets", icon="🎚️", url_path="presets"),
    st.Page(results_page, title="Results", icon="📈", url_path="results"),
]
st.navigation(pages).run()
