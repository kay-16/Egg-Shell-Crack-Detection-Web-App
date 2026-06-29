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
        /* 1. Hide the default 'Drag and drop file here' text and layout metadata */
        [data-testid="stFileUploaderDropzone"] > div > span,
        [data-testid="stFileUploaderDropzone"] div div,
        [data-testid="stFileUploaderFileName"] {
            display: none !important;
        }
        
        /* 2. Configure the dropzone container layout */
        [data-testid="stFileUploaderDropzone"] {
            display: flex !important;
            justify-content: center !important;
            flex-direction: column !important;
            align-items: center !important;
            border: none !important;
            background-color: transparent !important;
            padding: 0 !important;
        }

        /* 3. Style the upload button */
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
            
        /* 4. Force our custom text onto the button face */
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "Upload audio file" !important;
            display: block !important;
            font-size: 16px !important; 
            line-height: normal !important;
            color: white !important;
        }

        /* 5. Hide the interior default text inside the button */
        [data-testid="stFileUploaderDropzone"] button * {
            display: none !important;
        }

        /* 6. Custom styling for the green Detect Cracks / Tap button */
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
            
        /* 7. Force all native bordered containers to render a solid black outline */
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
    if cracked_count == 0:
        return "#2ECC71"   # green  – 0 cracked
    elif cracked_count <= 3:
        return "#E67E22"   # orange – 1-3 cracked
    else:
        return "#FF4B4B"   # red    – 4-5 cracked


def _run_models_on_audio(audio_input, models_selected: list) -> dict:
    """
    Pre-process *audio_input* (file-like or path) and run every selected model.
    Returns {model_key: "CRACKED"|"UNCRACKED"}.
    """
    processed_data, log_mel = preprocess_audio(audio_input)
    predictions = {}

    for model_key_str in models_selected:
        try:
            selected_path = MODEL_PATHS[model_key_str]

            if   "regnet"      in selected_path.lower(): model_key = "regnet_y"
            elif "efficientnet" in selected_path.lower(): model_key = "efficientnet_b0"
            elif "mobilenet"   in selected_path.lower(): model_key = "mobilenet_v3"
            elif "shufflenet"  in selected_path.lower(): model_key = "shufflenet_v2"

            predictions[model_key_str] = get_prediction(
                selected_path, processed_data, model_key
            )
        except Exception as e:
            st.error(f"Error loading model {model_key_str}: {e}")

    return predictions, log_mel


# ---------------------------------------------------------------------------
# Result dialog
# ---------------------------------------------------------------------------

@st.dialog("Results")
def show_result(tap_results: list, models_selected: list):

    total_taps = len(tap_results)
     # Check if the user is in multiple mode
    is_multiple_mode = st.session_state.get("single_radio") is None or on_multiple_mode

    # ════════════════════════════════════════════════════════════════════════
    # MULTI-MODEL MODE  (always 1 tap — show per-model grid, no tap summary)
    # ════════════════════════════════════════════════════════════════════════
    if is_multiple_mode:
        predictions = tap_results[0]["predictions"]
        log_mel     = tap_results[0]["log_mel"]


        st.markdown("<h2 style='text-align: center; margin-bottom: 0;'>Multi-model Results</h2>", unsafe_allow_html=True)

        st.markdown("<h3 style='text-align: center; margin-top: 20px; margin-bottom: 15px;'>Egg Classification:</h3>", unsafe_allow_html=True)

        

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
        # Overall summary — count taps where the single model said CRACKED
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
 
        # Per-tap breakdown
        for tap_idx, tap_data in enumerate(tap_results, start=1):
            predictions = tap_data["predictions"]
            log_mel     = tap_data["log_mel"]
 
            # Single model → one result value
            res   = next(iter(predictions.values()), "—")
            color = "#FF4B4B" if res == "CRACKED" else "#2ECC71"
 
            st.markdown(
                f"""
                <div style="display:flex; align-items:baseline; gap:12px;
                            margin-top:18px; margin-bottom:6px;">
                    <h3 style="margin:0;">Tap {tap_idx}</h3>
                    <span style="font-size:18px; font-weight:bold; color:{color};">{res}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
 
            st.write(f"##### Acoustic Signature – Tap {tap_idx}")
            fig = visualize_npy_spectrogram(log_mel, f"tap_{tap_idx}")
            st.pyplot(fig)
 
            if tap_idx < total_taps:
                st.divider()

    # ── Done button ──────────────────────────────────────────────────────────
    done_button = st.button(
        "Done",
        key="done_action",
        use_container_width=True
        # classes="w-fit mx-auto block bg-[#3772a5] text-white border-black px-6 mt-4"
    )

    if done_button:
        # To clear the result from state and refresh to start over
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
    st.info("Multi-model mode activated. Select 1 or more models.")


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

                if audio_file is not None:
                    st.audio(audio_file)

        # ── RIGHT: model selection + tap count + button ──────────────────────
        with col_right:

            options = [
                "regnet_y_800mf_hybrid",
                "regnet_y_800mf_all",
                "regnet_y_800mf_audio",
                "shufflenet_v2_no",
                "shufflenet_v2_audio",
            ]

            # Tap count selector — only shown in default (single-model) mode
            if not on_multiple_mode:
                num_taps = st.number_input(
                    "Number of taps (1–5):",
                    min_value=1,
                    max_value=5,
                    value=1,
                    step=1,
                    key="num_taps_input",
                )
            else:
                num_taps = 1  # multi-model mode always does a single tap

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

            # ── Tap button ───────────────────────────────────────────────────
            hardware_btn = st.button("Tap", key="auto_hardware_action")

            if hardware_btn:
                if not models_selected:
                    st.warning("Choose at least one model before proceeding", icon="⚠️")
                else:
                    tap_results = []
                    tap_status = st.empty()

                    with st.spinner(
                        f"Running {num_taps} tap(s) — analysing for cracks...",
                        show_time=True,
                    ):
                        for tap_idx in range(1, num_taps + 1):
                            tap_status.write(f"Tap {tap_idx} of {num_taps}…")
 
                            try:
                                # Trigger hardware and get cleaned audio + log-mel
                                clean_file, log_mel = trigger_hardware(tap_index=tap_idx)
 
                                # Run every selected model on this tap's audio
                                predictions, _ = _run_models_on_audio(
                                    clean_file, models_selected
                                )
 
                                tap_results.append(
                                    {"predictions": predictions, "log_mel": log_mel}
                                )
 
                            except Exception as e:
                                st.error(f"Tap {tap_idx} failed: {e}")
                                # Append a placeholder so tap numbering stays consistent
                                tap_results.append(
                                    {"predictions": {}, "log_mel": None}
                                )
 
                            # Brief pause between taps so the Arduino can reset
                            if tap_idx < num_taps:
                                time.sleep(1)

                    st.success(f"All {num_taps} tap(s) complete!")
                    st.session_state.classification_result = tap_results
                    show_result(tap_results, models_selected)