import streamlit as st
import pandas as pd
import st_tailwind as tw
from st_tailwind import tw_wrap
from pathlib import Path
import time
from src.inference_logic import preprocess_audio, get_prediction
from src.preprocessing import prepare_audio
from src.hardware_control import trigger_hardware
from src.visualize_lms import visualize_npy_spectrogram
# from src.visualize import visualize_npy_spectrogram

MODEL_PATHS = {
    "regnet_y_800mf_hybrid" : "models/regnet_y_800mf_hybrid_best_model.pth",
    "regnet_y_800mf_all"    : "models/regnet_y_800mf_all_best_model.pth",
    "regnet_y_800mf_audio"  : "models/regnet_y_800mf_audio_best_model.pth",
    "shufflenet_v2_no"      : "models/shufflenet_v2_no_best_model.pth",
    "shufflenet_v2_audio"   : "models/shufflenet_v2_audio_best_model.pth",
}

MODEL_DISPLAY_NAMES = {
    "regnet_y_800mf_hybrid": "RegNet Hybrid",
    "regnet_y_800mf_all"   : "RegNet All",
    "regnet_y_800mf_audio" : "RegNet Audio",
    "shufflenet_v2_no"     : "ShuffleNet No-Audio",
    "shufflenet_v2_audio"  : "ShuffleNet Audio",
}

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
    <style>
        [data-testid="stFileUploaderDropzone"] > div > span,
        [data-testid="stFileUploaderDropzone"] div div,
        [data-testid="stFileUploaderFileName"] {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            display: flex !important;
            justify-content: center !important;
            flex-direction: column !important;
            align-items: center !important;
            border: none !important;
            background-color: transparent !important;
            padding: 0 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #3772a5 !important;
            color: white !important;
            border: 1px solid #000000 !important;
            padding: 8px 20px !important;
            margin: 0 auto !important;
            display: block !important;
            font-size: 0 !important;
            border-radius: 4px !important;
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "Upload audio file" !important;
            display: block !important;
            font-size: 16px !important;
            line-height: normal !important;
            color: white !important;
        }
        [data-testid="stFileUploaderDropzone"] button * {
            display: none !important;
        }
        div.stButton button {
            background-color: #7bc040 !important;
            color: white !important;
            border-radius: 9999px !important;
            border: 1px solid black !important;
            padding: 10px 24px !important;
            font-weight: bold !important;
            width: fit-content !important;
            margin: 0 auto !important;
            display: block !important;
        }
        div[data-testid="stContainer"] {
            border: 1px solid #000000 !important;
        }
    </style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clear_old_results():
    if "classification_result" in st.session_state:
        del st.session_state.classification_result


def _crack_summary_color(cracked_count: int, total_taps: int) -> str:
    """Return a CSS color string based on how many taps were cracked."""
    if cracked_count <= 1:
        return "#2ECC71"   # green  – 0-1 cracked
    elif cracked_count <= 3:
        return "#E67E22"   # orange – 2-3 cracked
    else:
        return "#FF4B4B"   # red    – 4-5 cracked


def _run_models_on_audio(audio_input, models_selected: list):
    """
    Pre-process audio_input and run every selected model.
    Returns (predictions_dict, log_mel).
    """
    processed_data, log_mel = preprocess_audio(audio_input)
    predictions = {}

    for model_key_str in models_selected:
        try:
            selected_path = MODEL_PATHS[model_key_str]

            if   "regnet"       in selected_path.lower(): model_key = "regnet_y"
            elif "efficientnet" in selected_path.lower(): model_key = "efficientnet_b0"
            elif "mobilenet"    in selected_path.lower(): model_key = "mobilenet_v3"
            elif "shufflenet"   in selected_path.lower(): model_key = "shufflenet_v2"

            predictions[model_key_str] = get_prediction(
                selected_path, processed_data, model_key
            )
        except Exception as e:
            st.error(f"Error loading model {model_key_str}: {e}")

    return predictions, log_mel


# ---------------------------------------------------------------------------
# Result dialog
# ---------------------------------------------------------------------------

@st.dialog("Results", width="large")
def show_result(tap_results: list, models_selected: list):
    """
    Parameters
    ----------
    tap_results : list of dict
        One entry per tap: {"predictions": {model_key: label}, "log_mel": np.ndarray}
    models_selected : list of str
        Model keys that were run.
    """
    total_taps = len(tap_results)
    is_multiple_mode = st.session_state.get("single_radio") is None or on_multiple_mode

    # ════════════════════════════════════════════════════════════════════════
    # MULTI-MODEL MODE  (always 1 tap — show per-model grid, no tap summary)
    # ════════════════════════════════════════════════════════════════════════
    if is_multiple_mode:
        predictions = tap_results[0]["predictions"]
        log_mel     = tap_results[0]["log_mel"]

        st.markdown(
            "<h2 style='text-align:center; margin-bottom:4px;'>Multi-model Results</h2>",
            unsafe_allow_html=True,
        )
        model_names_str = ", ".join(MODEL_DISPLAY_NAMES.get(m, m) for m in models_selected)
        st.markdown(
            f"<p style='text-align:center; color:gray; margin-top:2px;'>Models: {model_names_str}</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<h3 style='text-align:center; margin-top:16px; margin-bottom:12px;'>Egg Classification:</h3>",
            unsafe_allow_html=True,
        )

        cols = st.columns(len(MODEL_DISPLAY_NAMES))
        for i, model_name in enumerate(MODEL_DISPLAY_NAMES):
            with cols[i]:
                header_title = MODEL_DISPLAY_NAMES[model_name]
                st.markdown(
                    f"""
                    <div style="background-color:black; color:white; text-align:center;
                                padding:6px 2px; font-size:11px; font-weight:bold;
                                border:1px solid black; border-bottom:none; min-height:40px;
                                display:flex; align-items:center; justify-content:center;">
                        {header_title}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if model_name in predictions:
                    status_label  = predictions[model_name]
                    display_label = status_label
                    text_color    = "#2ECC71" if status_label == "UNCRACKED" else "#FF4B4B"
                else:
                    display_label = "Unselected"
                    text_color    = "gray"

                st.markdown(
                    f"""
                    <div style="border:2px solid black; height:90px; display:flex;
                                align-items:center; justify-content:center; text-align:center;
                                background-color:white; padding:4px;">
                        <span style="color:{text_color}; font-weight:bold; font-size:13px;">
                            {display_label}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.write("### Acoustic Signature Analysis")
        fig = visualize_npy_spectrogram(log_mel, "tap_1")
        st.pyplot(fig)

    # ════════════════════════════════════════════════════════════════════════
    # DEFAULT MODE  (1 model, 1–5 taps — summary at top, per-tap verdict)
    # ════════════════════════════════════════════════════════════════════════
    else:
        taps_cracked  = sum(
            1 for td in tap_results
            if "CRACKED" in td["predictions"].values()
        )
        overall_color = _crack_summary_color(taps_cracked, total_taps)

        st.markdown(
            "<h2 style='text-align:center; margin-bottom:4px;'>Results</h2>",
            unsafe_allow_html=True,
        )
        active_model_name = (
            MODEL_DISPLAY_NAMES.get(models_selected[0], models_selected[0])
            if models_selected else "Unknown Model"
        )
        st.markdown(
            f"<p style='text-align:center; color:gray; margin-top:2px;'>Model: {active_model_name}</p>",
            unsafe_allow_html=True,
        )

        tap_word = "taps" if total_taps > 1 else "tap"
        cracked_tap_nums   = [str(i + 1) for i, td in enumerate(tap_results)
                              if "CRACKED" in td["predictions"].values()]
        uncracked_tap_nums = [str(i + 1) for i, td in enumerate(tap_results)
                              if "CRACKED" not in td["predictions"].values()]
        cracked_str   = ", ".join(f"Tap {n}" for n in cracked_tap_nums)   or "None"
        uncracked_str = ", ".join(f"Tap {n}" for n in uncracked_tap_nums) or "None"

        summary_html = (
            f"<div style=\"text-align:center; padding:8px 0 2px 0;\">"
            f"<span style=\"font-size:26px; font-weight:bold; color:{overall_color};\">"
            f"{taps_cracked} out of {total_taps} {tap_word}: CRACKED"
            f"</span></div>"
            f"<div style=\"text-align:center; margin-top:6px; line-height:1.8;\">"
            f"<span style=\"color:#FF4B4B; font-weight:bold;\">Cracked:</span> "
            f"<span style=\"color:#FF4B4B;\">{cracked_str}</span>"
            f"&nbsp;&nbsp;|&nbsp;&nbsp;"
            f"<span style=\"color:#2ECC71; font-weight:bold;\">Uncracked:</span> "
            f"<span style=\"color:#2ECC71;\">{uncracked_str}</span>"
            f"</div>"
        )
        st.markdown(summary_html, unsafe_allow_html=True)

        st.divider()

        # ── Horizontal results table (one column per tap) ──────────────────
        if total_taps == 1:
            # Single tap: keep it simple, no table needed
            predictions = tap_results[0]["predictions"]
            log_mel     = tap_results[0]["log_mel"]
            res   = next(iter(predictions.values()), "—")
            color = "#FF4B4B" if res == "CRACKED" else "#2ECC71"
            st.markdown(
                f"""
                <div style="display:flex; align-items:baseline; gap:12px;
                            margin-top:18px; margin-bottom:6px;">
                    <h3 style="margin:0;">Tap 1</h3>
                    <span style="font-size:18px; font-weight:bold; color:{color};">{res}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("##### Acoustic Signature")
            import matplotlib.pyplot as plt
            import librosa.display
            fig, ax = plt.subplots(figsize=(5, 3))
            img = librosa.display.specshow(
                log_mel, sr=44100, hop_length=512,
                x_axis="time", y_axis="mel", ax=ax
            )
            fig.colorbar(img, ax=ax, format="%+2.0f dB")
            ax.set_title("")
            plt.tight_layout(pad=0.3)
            _, center, _ = st.columns([0.5, 3, 0.5])
            with center:
                st.pyplot(fig)
            plt.close(fig)

        else:
            import matplotlib.pyplot as plt
            import librosa.display
            import io, base64

            # Figsize scales down as tap count grows
            fig_w = {2: 4.5, 3: 3.5, 4: 2.8, 5: 2.2}.get(total_taps, 4.5)
            fig_h = fig_w * 0.65

            # Pre-render all spectrograms to base64 PNGs
            spec_b64 = []
            for tap_data in tap_results:
                log_mel = tap_data["log_mel"]
                if log_mel is not None:
                    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
                    img = librosa.display.specshow(
                        log_mel, sr=44100, hop_length=512,
                        x_axis="time", y_axis="mel", ax=ax
                    )
                    fig.colorbar(img, ax=ax, format="%+2.0f dB")
                    ax.set_title("")
                    plt.tight_layout(pad=0.3)
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
                    plt.close(fig)
                    buf.seek(0)
                    spec_b64.append(base64.b64encode(buf.read()).decode())
                else:
                    spec_b64.append(None)

            # Build unified 3-row table: header | result | spectrogram
            col_w = f"{100 // total_taps}%"

            header_cells = "".join(
                f"<th style='background-color:black; color:white; text-align:center; "
                f"padding:6px 4px; font-size:12px; font-weight:bold; "
                f"border:1px solid black; width:{col_w};'>Tap {i+1}</th>"
                for i in range(total_taps)
            )

            result_cells = ""
            for td in tap_results:
                res   = next(iter(td["predictions"].values()), "—")
                bg    = "#FFF0F0" if res == "CRACKED" else "#F0FFF4"
                color = "#FF4B4B" if res == "CRACKED" else "#2ECC71"
                result_cells += (
                    f"<td style='border:2px solid black; text-align:center; "
                    f"padding:8px 4px; background-color:{bg};'>"
                    f"<span style='color:{color}; font-weight:bold; font-size:13px;'>{res}</span>"
                    f"</td>"
                )

            spec_cells = ""
            for b64 in spec_b64:
                if b64:
                    spec_cells += (
                        f"<td style='border:2px solid black; text-align:center; "
                        f"padding:4px; background-color:white;'>"
                        f"<img src='data:image/png;base64,{b64}' "
                        f"style='width:100%; height:auto; display:block;'/>"
                        f"</td>"
                    )
                else:
                    spec_cells += (
                        f"<td style='border:2px solid black; text-align:center; "
                        f"color:gray; padding:8px;'>No data</td>"
                    )

            table_html = (
                f"<table style='border-collapse:collapse; width:100%; margin-top:14px; table-layout:fixed;'>"
                f"<thead><tr>{header_cells}</tr></thead>"
                f"<tbody>"
                f"<tr>{result_cells}</tr>"
                f"<tr>{spec_cells}</tr>"
                f"</tbody>"
                f"</table>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

    # ── Done button ──────────────────────────────────────────────────────────
    if st.button("Done", key="done_action", use_container_width=True):
        if "classification_result" in st.session_state:
            del st.session_state.classification_result
        st.rerun()


# ---------------------------------------------------------------------------
# Setup & UI
# ---------------------------------------------------------------------------

tw.initialize_tailwind()

on_multiple_mode = st.toggle(
    "Switch to Multi-model Mode", value=False, on_change=clear_old_results
)

if on_multiple_mode:
    st.info("Multi-model mode activated. Select at least 1 model.")


if "classification_result" not in st.session_state:

    with st.container(border=True, width=680, height=540):
        st.write("CNN-based EggCrack Detection")
        col_left, col_right = st.columns([3, 2])

        # ── LEFT: upload area ────────────────────────────────────────────────
        with col_left:
            with st.container(border=True, width=500, height=260):
                image_spot = st.empty()
                text_spot  = st.empty()

                audio_file = st.file_uploader(
                    "uploader",
                    type=["mp3", "wav", "ogg"],
                    label_visibility="collapsed",
                    key=f"file_uploader_{st.session_state.get('_file_uploader_key', 0)}",
                )

                if audio_file is None:
                    with image_spot.container():
                        sub1, sub2, sub3 = st.columns([2, 2, 1])
                        sub2.image("assets/mic_plus.svg", width=60)
                else:
                    with image_spot.container():
                        sub1, sub2, sub3 = st.columns([2, 4, 1])
                        sub2.image("assets/waveform.svg", width=180)
                        text_spot.markdown(
                            f"<p style='text-align:center; color:#3772a5;'>{audio_file.name}</p>",
                            unsafe_allow_html=True,
                        )
                        # Remove button sits right below the waveform icon
                        if sub2.button("✕ Remove audio", key="remove_audio"):
                            st.session_state["_file_uploader_key"] = st.session_state.get("_file_uploader_key", 0) + 1
                            st.rerun()

                if audio_file is not None:
                    st.audio(audio_file)

        # Determine mode: upload mode if a file is present, tap mode otherwise
        upload_mode = audio_file is not None

        # ── RIGHT: model selection + tap count + button ──────────────────────
        with col_right:

            options = [
                "regnet_y_800mf_hybrid",
                "regnet_y_800mf_all",
                "regnet_y_800mf_audio",
                "shufflenet_v2_no",
                "shufflenet_v2_audio",
            ]

            # Tap count — hidden in upload mode (always 1) and multi-model mode
            if not on_multiple_mode and not upload_mode:
                num_taps = st.number_input(
                    "Number of taps (1–5):",
                    min_value=1,
                    max_value=5,
                    value=1,
                    step=1,
                    key="num_taps_input",
                )
            else:
                num_taps = 1  # upload mode and multi-model mode always run 1

            # ── Model selection ──────────────────────────────────────────────
            if on_multiple_mode:
                st.write("**Choose one or more models:**")
                models_selected = []

                with st.container():
                    for option in options:
                        is_checked = st.checkbox(
                            option,
                            value=(option == "regnet_y_800mf_hybrid"),
                            key=f"chk_{option}",
                        )
                        if is_checked:
                            models_selected.append(option)

            else:
                st.write("**Please select a model:**")
                model_selected_btn = st.radio(
                    "Model Selection",
                    options,
                    index=None,
                    key="single_radio",
                    on_change=clear_old_results,
                )
                models_selected = [model_selected_btn] if model_selected_btn else []

            # ── Action button: "Detect" for upload mode, "Tap" for hardware ──
            btn_label = "Detect" if upload_mode else "Tap"
            action_btn = st.button(btn_label, key="auto_hardware_action")

            if action_btn:
                if not models_selected:
                    st.warning("Choose at least one model before proceeding", icon="⚠️")
                else:
                    tap_results = []

                    if upload_mode:
                        # ── Upload mode: run inference directly on the file ───
                        with st.spinner("Analysing audio for cracks...", show_time=True):
                            try:
                                predictions, log_mel = _run_models_on_audio(
                                    audio_file, models_selected
                                )
                                tap_results.append(
                                    {"predictions": predictions, "log_mel": log_mel}
                                )
                            except Exception as e:
                                st.error(f"Detection failed: {e}")

                        if tap_results:
                            st.success("Detection complete!")
                            st.session_state.classification_result = tap_results
                            show_result(tap_results, models_selected)

                    else:
                        # ── Tap mode: trigger hardware N times ───────────────
                        tap_status = st.empty()

                        with st.spinner("Analysing for cracks...", show_time=True):
                            for tap_idx in range(1, num_taps + 1):
                                tap_status.write(f"Tap {tap_idx} of {num_taps}…")

                                try:
                                    clean_file, log_mel = trigger_hardware(tap_index=tap_idx)

                                    predictions, _ = _run_models_on_audio(
                                        clean_file, models_selected
                                    )

                                    tap_results.append(
                                        {"predictions": predictions, "log_mel": log_mel}
                                    )

                                except Exception as e:
                                    st.error(f"Tap {tap_idx} failed: {e}")
                                    tap_results.append(
                                        {"predictions": {}, "log_mel": None}
                                    )

                                if tap_idx < num_taps:
                                    time.sleep(1)

                        st.success(f"All {num_taps} tap(s) complete!")
                        st.session_state.classification_result = tap_results
                        show_result(tap_results, models_selected)