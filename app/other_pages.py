"""The Uncertainty, Presets and Results pages, reached through the sidebar."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synth_detective.params import PARAM_SPEC, PARAM_NAMES, params_to_dict, dict_to_params  # noqa: E402
from synth_detective.losses import LOSS_NAMES, all_distances  # noqa: E402
from synth_detective.pipeline import METHODS  # noqa: E402
from synth_detective.uncertainty import multi_seed, uncertainty_report  # noqa: E402
from synth_detective.presets import preset_dict, save_preset, load_preset, PRESET_DIR  # noqa: E402
from synth_detective.evaluate import RESULTS_DIR, summarize  # noqa: E402

from app.ui_helpers import (  # noqa: E402
    METHOD_LABELS, get_synth, fm_mode_selector, wav_bytes, spectrogram_png, waveform_png, param_table, PARAM_TABLE_HEIGHT,
)


def _need_target() -> bool:
    if "target_audio" not in st.session_state:
        st.info("Pick a target on the Live comparison page first.")
        return True
    st.caption(f"Target: `{st.session_state['target_name']}`")
    return False


# ================================================================== uncertainty
def uncertainty_page():
    st.title("📊 Uncertainty")
    st.caption("The same search is repeated with different seeds. A tight spread means the target constrains "
               "that parameter; a loose spread means it hardly matters, or several settings sound the same.")
    if _need_target():
        return
    synth = get_synth(fm_mode_selector())
    c1, c2, c3, c4 = st.columns(4)
    method = c1.selectbox("Method", METHODS, index=2, format_func=lambda m: METHOD_LABELS[m], key="unc_method")
    loss = c2.selectbox("Measure", LOSS_NAMES, index=LOSS_NAMES.index("logmel"), key="unc_loss")
    n_seeds = c3.number_input("Runs", 2, 20, 4, key="unc_runs")
    budget = c4.number_input("Budget per run", 100, 10000, 800, step=100, key="unc_budget")
    if st.button("▶ Run repeated searches", type="primary"):
        prog = st.progress(0.0, text="starting")
        params, losses, _ = multi_seed(
            method, synth, st.session_state["target_audio"], loss, int(budget), range(int(n_seeds)),
            callback=lambda s, r: prog.progress((s + 1) / n_seeds, text=f"run {s + 1}/{n_seeds}  best = {r.best_loss:.4f}"))
        rep = uncertainty_report(params, losses, truth=st.session_state.get("target_truth"))
        st.session_state["uncertainty"] = {r["param"]: float(r["std"]) for _, r in rep.iterrows()}
        st.session_state["unc_report"] = rep
        st.session_state["unc_params"] = params
        st.session_state["unc_losses"] = losses

    if "unc_report" not in st.session_state:
        return
    rep = st.session_state["unc_report"]
    P = st.session_state["unc_params"].numpy()
    st.dataframe(rep.round(4), hide_index=True, width="stretch")
    fig, ax = plt.subplots(figsize=(10, 3))
    for i in range(len(PARAM_NAMES)):
        ax.scatter([i] * P.shape[0], P[:, i], alpha=0.6)
    ax.set_xticks(range(len(PARAM_NAMES)))
    ax.set_xticklabels(PARAM_NAMES, rotation=30)
    ax.set_ylim(0, 1)
    ax.set_ylabel("normalised value")
    ax.set_title("parameter values found by each run")
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.markdown("Listen to each run's result:")
    cols = st.columns(min(P.shape[0], 6))
    for i in range(P.shape[0]):
        col = cols[i % len(cols)]
        col.caption(f"run {i}: {float(st.session_state['unc_losses'][i]):.4f}")
        with torch.no_grad():
            col.audio(wav_bytes(synth(st.session_state["unc_params"][i])[0]), format="audio/wav")


# ================================================================== presets
def _reset_sliders(params: torch.Tensor):
    st.session_state["edit_params"] = params
    for k in PARAM_NAMES:
        st.session_state.pop(f"slider_{k}", None)


def presets_page():
    st.title("🎚️ Presets")
    st.caption("Edit the ten parameters by hand, listen, and save or load preset files.")
    synth = get_synth(fm_mode_selector())
    if "edit_params" not in st.session_state:
        st.session_state["edit_params"] = torch.full((len(PARAM_NAMES),), 0.5)
    unc = st.session_state.get("uncertainty", {})

    run = st.session_state.get("run")
    finished = [k for k in METHOD_LABELS if run is not None and k in run.results]
    if finished:
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        pick = c1.selectbox("Load a result from the last comparison run", finished, format_func=lambda k: METHOD_LABELS[k])
        if c2.button("Load result"):
            _reset_sliders(run.results[pick]["params"].clone())
            st.rerun()

    cur = params_to_dict(st.session_state["edit_params"])
    cols = st.columns(2)
    new = {}
    for i, p in enumerate(PARAM_SPEC):
        col = cols[i % 2]
        label = f"{p.name} ({p.unit})" + (f"  · std {unc[p.name]:.2f}" if p.name in unc else "")
        if p.scale == "log":
            v = col.slider(label, float(np.log10(p.low)), float(np.log10(p.high)), float(np.log10(max(cur[p.name], p.low))),
                           format="10^%.2f", help=p.description, key=f"slider_{p.name}")
            new[p.name] = 10 ** v
        else:
            new[p.name] = col.slider(label, float(p.low), float(p.high), float(cur[p.name]), help=p.description, key=f"slider_{p.name}")
    edited = dict_to_params(new, real=True)
    with torch.no_grad():
        audio = synth(edited)[0]

    c1, c2, c3 = st.columns([1.2, 2, 2])
    with c1:
        st.audio(wav_bytes(audio), format="audio/wav")
        st.dataframe(param_table(edited, unc or None), hide_index=True, width="stretch", height=PARAM_TABLE_HEIGHT)
    c2.image(waveform_png(audio), width=420, caption="waveform")
    c3.image(spectrogram_png(audio), width=420, caption="spectrogram")
    if "target_audio" in st.session_state:
        st.caption(f"Distance to the current target `{st.session_state['target_name']}`:")
        st.dataframe(pd.DataFrame([all_distances(audio, st.session_state["target_audio"])]).round(4), hide_index=True)

    st.divider()
    c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
    name = c1.text_input("Preset name", "manual_preset")
    preset = preset_dict(edited, name, target=st.session_state.get("target_name", ""), uncertainty=unc)
    c2.download_button("⬇ Download preset JSON", json.dumps(preset, indent=2), file_name=f"{name}.json", mime="application/json")
    if c3.button("Save to presets/"):
        st.success(f"saved {save_preset(preset)}")

    saved = sorted(PRESET_DIR.glob("*.json")) if PRESET_DIR.exists() else []
    c1, c2 = st.columns([2, 2], vertical_alignment="bottom")
    if saved:
        pick = c1.selectbox("Load a saved preset", [p.name for p in saved])
        if c1.button("Load"):
            _reset_sliders(load_preset(PRESET_DIR / pick)[0])
            st.rerun()
    uploaded = c2.file_uploader("or upload a preset JSON", type=["json"], key="preset_upload")
    if uploaded is not None and st.session_state.get("preset_upload_id") != uploaded.file_id:
        st.session_state["preset_upload_id"] = uploaded.file_id
        d = json.loads(uploaded.getvalue())
        _reset_sliders(dict_to_params(d["params_normalized"], real=False))
        st.rerun()


# ================================================================== results
def results_page():
    st.title("📈 Results")
    st.caption("CSV files written by `scripts/run_eval.py`.")
    csvs = sorted(RESULTS_DIR.glob("eval_*.csv")) if RESULTS_DIR.exists() else []
    csvs = [c for c in csvs if not c.name.endswith("_summary.csv") and "_tests_" not in c.name]
    if not csvs:
        st.info("No results yet. Run `python scripts/run_eval.py` first.")
    else:
        pick = st.selectbox("Result file", [c.name for c in csvs])
        df = pd.read_csv(RESULTS_DIR / pick)
        st.markdown(f"{len(df)} rows · targets: {df['target'].nunique()} · methods: {', '.join(sorted(df['method'].unique()))}")
        st.dataframe(summarize(df), width="stretch")
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
        df.boxplot(column="best_loss", by="method", ax=axes[0])
        axes[0].set_title("best loss")
        df.boxplot(column="seconds", by="method", ax=axes[1])
        axes[1].set_title("seconds")
        df.groupby("method")["success"].mean().plot.bar(ax=axes[2])
        axes[2].set_title("success rate")
        plt.suptitle("")
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        if "err_mean" in df.columns:
            err = df.groupby("method")[[f"err_{k}" for k in PARAM_NAMES]].mean().T
            err.index = PARAM_NAMES
            st.bar_chart(err)
        with st.expander("raw rows"):
            st.dataframe(df, width="stretch")
    for png in sorted(RESULTS_DIR.glob("*.png")) if RESULTS_DIR.exists() else []:
        st.image(str(png), caption=png.name)
