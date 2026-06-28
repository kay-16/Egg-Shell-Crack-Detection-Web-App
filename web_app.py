import streamlit as st
import pandas as pd
import st_tailwind as tw
from st_tailwind import tw_wrap
from pathlib import Path
import time
from src.inference_logic import preprocess_audio, get_prediction
from src.preprocessing import prepare_audio
# from src.visualize_lms import visualize_npy_spectrogram
from src.visualize import visualize_npy_spectrogram

MODEL_PATHS = {
    "regnet_y_800mf_hybrid" : "models/regnet_y_800mf_hybrid_best_model.pth",
    "regnet_y_800mf_all" : "models/regnet_y_800mf_all_best_model.pth",
    "regnet_y_800mf_audio": "models/regnet_y_800mf_audio_best_model.pth",
    "shufflenet_v2_no" : "models/shufflenet_v2_no_best_model.pth",
    "shufflenet_v2_audio": "models/shufflenet_v2_audio_best_model.pth",
}

# Removes some audio upload elements (UI-related)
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

        /* 3. Style the upload button perfectly (handles both empty and uploaded states) */
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #3772a5 !important;
            color: white !important;
            border: 1px solid #000000 !important; 
            padding: 8px 20px !important;
            margin: 0 auto !important;
            display: block !important;
            font-size: 0 !important; /* Hides default 'Browse files' text */
            border-radius: 4px !important;
        }
            
        /* 4. Force our custom text onto the button face universally */
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "Upload audio file" !important;
            display: block !important;
            font-size: 16px !important; 
            line-height: normal !important;
            color: white !important;
        }

        /* 5. Hide the interior default text inside the button container */
        [data-testid="stFileUploaderDropzone"] button * {
            display: none !important;
        }

        /* 6. Custom styling for the green Detect Cracks button */
        div.stButton button {
        background-color: #7bc040 !important;
        color: white !important;
        border-radius: 9999px !important; /* Rounded-full pill shape */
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


def clear_old_results():
    if "classification_result" in st.session_state:
        del st.session_state.classification_result


# --- Classification Result
@st.dialog("Results")
def show_result(res_dict, log_mel):
    # Check if the user is in multiple mode 
    is_multiple_mode = st.session_state.get("single_radio") is None or on_multiple_mode

    if is_multiple_mode:
        st.markdown("<h2 style='text-align: center; margin-bottom: 0;'>Multi-model Results</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='text-align: center; color: gray;'>Audio File: {audio_file.name}</p>", unsafe_allow_html=True)
        st.markdown("<h3 style='text-align: center; margin-top: 20px; margin-bottom: 15px;'>Egg Classification:</h3>", unsafe_allow_html=True)

        possible_models = {
            "regnet_y_800mf_hybrid": "RegNet Hybrid", 
            "regnet_y_800mf_all": "RegNet All", 
            "regnet_y_800mf_audio": "RegNet Audio",
            "shufflenet_v2_no": "ShuffleNet No-Audio",
            "shufflenet_v2_audio": "ShuffleNet Audio"
        }

        cols = st.columns(5)

        for i, model_name in enumerate(possible_models):
            with cols[i]:

                header_title = possible_models.get(model_name, model_name)

                # 1. Header label for each column
                st.markdown(
                        f"""
                        <div style="background-color: black; color: white; text-align: center; 
                                padding: 6px 2px; font-size: 11px; font-weight: bold; 
                                border: 1px solid black; border-bottom: none; min-height: 40px;
                                display: flex; align-items: center; justify-content: center;">
                        {header_title}
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                
                # 2. Determine result value and color based on chosen model by user
                if model_name in res_dict:
                    status_label = res_dict[model_name] # whether CRACKED or UNCRACKED

                    if status_label == "UNCRACKED":
                        display_label = "UNCRACKED"
                        text_color = "#2ECC71"

                    else:
                        display_label = "CRACKED"
                        text_color = "#FF4B4B"
                else:
                    display_label = "Unselected"
                    text_color = "gray"

                # 3. Render the card cell below the header
                st.markdown(
                    f"""
                    <div style="border: 2px solid black; height: 90px; display: flex; 
                                align-items: center; justify-content: center; text-align: center;
                                background-color: white; padding: 4px;">
                        <span style="color: {text_color}; font-weight: bold; font-size: 13px;">
                            {display_label}
                        </span>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )


    # If single mode is chosen/switch is untoggled 
    else:
        st.write(f"audio file: {audio_file.name}")

        # --- THE SAFETY CHECK FIX ---
        # If a plain string arrives (Single Mode legacy call), wrap it in a dict automatically
        if isinstance(res_dict, str):
            # We can use a generic label or check session state for the active model name
            active_model = st.session_state.get("single_radio", "Selected Model")
            res_dict = {active_model: res_dict}

        model_list = {
            "regnet_y_800mf_hybrid": "RegNet Hybrid", 
            "regnet_y_800mf_all": "RegNet All", 
            "regnet_y_800mf_audio": "RegNet Audio",
            "shufflenet_v2_no": "ShuffleNet No-Audio",
            "shufflenet_v2_audio": "ShuffleNet Audio"
        }

        # Loop through results dictionary to handle both single and multiple mode outputs uniformly
        for model_name, res in res_dict.items():
            display_name = model_list.get(model_name, model_name)

            # Color based on results
            color = "#FF4B4B" if res == "CRACKED" else "#2ECC71"
            st.markdown(
                f"""
                <div style="text-align: center;">
                    <span style="font-weight: bold;">
                        {display_name} Result:
                    </span>
                    <h1 style="color: {color}; font-weight: bold;">
                        {res}
                    </span>
                </div>
                """, 
                unsafe_allow_html=True
            )
        # st.write(res_dict)


    # Render the Spectrogram inside the popup dialog
    st.write('### Acoustic Signature Analysis')
    visualize_npy_spectrogram(log_mel, audio_file.name)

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



# --- Setup & UI

# Call to integrate Tailwind
tw.initialize_tailwind()

# SWITCH MODE FEATURE 
on_multiple_mode = st.toggle("Switch to Multiple Mode", value=False, on_change=clear_old_results)

if on_multiple_mode:
    st.info("Multiple mode activated. Select at least 1 model.")


if "classification_result" not in st.session_state:

     with st.container(border=True, width=680, height=500):
        st.write("CNN-based EggCrack Detection")
        col_left, col_right = st.columns([3,2])

        # LEFT SIDE OF THE CONTAINER (upload area)
        with col_left:
            with st.container(border=True, width=500, height=260):
                # Placeholders
                image_spot = st.empty()
                text_spot = st.empty()

                # Call the uploader (define 'audio_file')
                audio_file = st.file_uploader(
                    "uploader",
                    type=["mp3","wav","ogg"],
                    label_visibility="collapsed"
                )

                # Upload file (Uploader)
                if audio_file is None:
                    with image_spot.container():
                        sub1, sub2, sub3 = st.columns([2, 2, 1])
                        # Mic Image
                        sub2.image("assets/mic_plus.svg", width=60)
                else:
                    with image_spot.container():
                        sub1, sub2, sub3 = st.columns([2, 4, 1])
                        # Show audio player if a file is uploaded
                        sub2.image("assets/waveform.svg", width=180)
                        text_spot.markdown(f"<p style='text-align:center; color:#3772a5;'>{audio_file.name}</p>", unsafe_allow_html=True)

                # Show audio player if a file is uploaded (Upload done)
                if audio_file is not None:
                    st.audio(audio_file)


        # RIGHT SIDE OF THE CONTAINER (radio buttons, detect button)
        with col_right:

            options = [
                    "regnet_y_800mf_hybrid", 
                    "regnet_y_800mf_all", 
                    "regnet_y_800mf_audio",
                    "shufflenet_v2_no",
                    "shufflenet_v2_audio"
            ]

        # --- SWITCH MODE 
            # SWITCH TO MULTIPLE MODE LOGIC
            if on_multiple_mode:
                st.write("**Choose one or more models:**")
                
                # Create an empty list to store the user's checked choices
                models_selected = []
                
                # Wrap the checkboxes in a container to keep the spacing neat
                with st.container():
                    for option in options:
                        # If checked, add the model name to our selection list
                        # Setting the first one to True by default so the list isn't empty
                        is_checked = st.checkbox(
                            option, 
                            value=(option == "regnet_y_800mf_hybrid"),
                            key=f"chk_{option}"
                        )
                        if is_checked:
                            models_selected.append(option)
                

            # IF SWITCH NOT CLICKED, ORIGINAL MODE IS ON
            else:
                st.write("**Please select a model:**")

                model_selected_btn = st.radio(
                    "Model Selection",
                    options,
                    index=None, 
                    key="single_radio", 
                    on_change=clear_old_results # clears memory when switching models
                )

                # If user picks a model, put in the list, otherwise list is empty
                models_selected = [model_selected_btn] if model_selected_btn else []


            hardware_btn = st.button(
                "Tap",
                key="auto_hardware_action"
            )

            # DETECT BUTTON
            # detect_button = st.button(
            #     "Detect Cracks", 
            #     key="detect_action"
            # )

            # Check if button was clicked
            if hardware_btn: 
                # if no file upload
                if not audio_file:
                    st.warning("Choose an audio file to detect", icon="⚠️")

                # if no model selected
                elif not models_selected:
                    st.warning("Choose at least one model before proceeding", icon="⚠️")

                # if file upload and model are selected, proceed with detection
                else: 
                    with st.spinner("Analysing audio for cracks...", show_time=True):
                        # # Get the file path from the mapping dictionary
                        # selected_path = MODEL_PATHS[model_selected_btn]
                        # selected_model = selected_path.split("/")
                        # selected_model = selected_model[1].split('_') 

                        # selected_model = "_".join(selected_model[:2])

                        processed_data, log_mel = preprocess_audio(audio_file)

                        batch_predictions = {}

                        for model_key_str in models_selected:
                            try:
                                selected_path = MODEL_PATHS[model_key_str]

                                if "regnet" in selected_path.lower(): model_key = "regnet_y"
                                elif "efficientnet" in selected_path.lower(): model_key = "efficientnet_b0"
                                elif "mobilenet" in selected_path.lower(): model_key = "mobilenet_v3"
                                elif "shufflenet" in selected_path.lower(): model_key = "shufflenet_v2"

                                # Run the actual model and get results
                                prediction_result = get_prediction(selected_path, processed_data, model_key) # PUT ACTUAL MODEL OUTPUT HERE (cracked/uncracked)

                                batch_predictions[model_key_str] = prediction_result

                            except Exception as e:
                                st.error(f"Error loading model: {e},{model_key_str}")

                        time.sleep(3)
                        st.success("Detection Done!")

                        st.session_state.classification_result = batch_predictions

                        # Pass both variables into the popup dialog
                        show_result(batch_predictions, log_mel)




