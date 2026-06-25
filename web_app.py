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


# --- Classification Result
@st.dialog("Results")
def show_result(res, log_mel):
    st.write(f"Audio File: {audio_file.name}")

    # Color based on results
    color = "#FF4B4B" if res == "CRACKED" else "#2ECC71"

    st.markdown(
            f"""
            <div style="text-align: center;">
                <h3>Egg Classification:</h3>
                <h1 style="color: {color}; margin-bottom: 10;">{res}</h1>  
            </div>
            """, 
            unsafe_allow_html=True
        )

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
on_multiple_mode = st.toggle("Switch to Multiple Mode")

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
                    key="single_radio"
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

                        st.session_state.classification_result = prediction_result

                        # Pass both variables into the popup dialog
                        show_result(prediction_result, log_mel)





# FOR HARDWARE AUTOMATION

# import streamlit as st
# import pandas as pd
# import st_tailwind as tw
# from st_tailwind import tw_wrap
# from pathlib import Path
# import time

# from src.inference_logic import preprocess_audio, get_prediction
# from src.preprocessing import prepare_audio
# from src.visualize_lms import visualize_npy_spectrogram
# from src.hardware_control import trigger_hardware

# MODEL_PATHS = {
#     "regnet_y_800mf_hybrid" : "models/regnet_y_800mf_hybrid_best_model.pth",
#     "regnet_y_800mf_all" : "models/regnet_y_800mf_all_best_model.pth",
#     "regnet_y_800mf_audio": "models/regnet_y_800mf_audio_best_model",
#     "shufflenet_v2_no" : "models/shufflenet_v2_no_best_model.pth",
#     "shufflenet_v2_audio": "models/shufflenet_v2_audio_best_model",
# }

# # "shufflenet_v2_audio_spec" : "models/shufflenet_v2_audio_spec_best_model.pth",
# # "efficientnet_b0_audio_spec" : "models/efficientnet_b0_audio_spec_best_model.pth",
# # "mobilenet_v3_audio" : "models/mobilenet_v3_audio_best_model.pth",

# # Removes some audio upload elements (UI-related)
# st.markdown("""
#     <style>
#         /* 1. Hide the default 'Drag and drop file here' text and layout metadata */
#         [data-testid="stFileUploaderDropzone"] > div > span,
#         [data-testid="stFileUploaderDropzone"] div div,
#         [data-testid="stFileUploaderFileName"] {
#             display: none !important;
#         }
        
#         /* 2. Configure the dropzone container layout */
#         [data-testid="stFileUploaderDropzone"] {
#             display: flex !important;
#             justify-content: center !important;
#             flex-direction: column !important;
#             align-items: center !important;
#             border: none !important;
#             background-color: transparent !important;
#             padding: 0 !important;
#         }

#         /* 3. Style the upload button perfectly (handles both empty and uploaded states) */
#         [data-testid="stFileUploaderDropzone"] button {
#             background-color: #3772a5 !important;
#             color: white !important;
#             border: 1px solid #000000 !important; 
#             padding: 8px 20px !important;
#             margin: 0 auto !important;
#             display: block !important;
#             font-size: 0 !important; /* Hides default 'Browse files' text */
#             border-radius: 4px !important;
#         }
            
#         /* 4. Force our custom text onto the button face universally */
#         [data-testid="stFileUploaderDropzone"] button::after {
#             content: "Upload audio file" !important;
#             display: block !important;
#             font-size: 16px !important; 
#             line-height: normal !important;
#             color: white !important;
#         }

#         /* 5. Hide the interior default text inside the button container */
#         [data-testid="stFileUploaderDropzone"] button * {
#             display: none !important;
#         }

#         /* 6. Custom styling for the green Detect Cracks button */
#         div.stButton button {
#         background-color: #7bc040 !important;
#         color: white !important;
#         border-radius: 9999px !important; /* Rounded-full pill shape */
#         border: 1px solid black !important;
#         padding: 10px 24px !important;
#         font-weight: bold !important;
#         width: fit-content !important;
#         margin: 0 auto !important;
#         display: block !important;
#         }     
            
#         /* 7. Force all native bordered containers to render a solid black outline */
#         div[data-testid="stContainer"] {
#             border: 1px solid #000000 !important;
#         }
#     </style>
# """, unsafe_allow_html=True)


# # --- Classification Result (FOR AUTOMATED HARDWARE)
# @st.dialog("Results")
# def show_result(res, log_mel, recorded_file=None):
    
#     # For automated hardware file, extract its name. Otherwise use the uploader.
#     if recorded_file is not None:
#         # Path(recorded_file).name converts "folder/audio.wav" -> "audio.wav"
#         display_name = Path(recorded_file).name 
#         save_reference = recorded_file
#     else:
#         display_name = audio_file.name if audio_file is not None else "Live Recording"
#         save_reference = display_name

#     st.write(f"Audio Source: {display_name}")

#     # Color based on results
#     color = "#FF4B4B" if res == "CRACKED" else "#2ECC71"

#     st.markdown(
#         f"""
#         <div style="text-align: center;">
#             <h3>Egg Classification:</h3>
#             <h1 style="color: {color}; margin-bottom: 10;">{res}</h1>  
#         </div>
#         """, 
#         unsafe_allow_html=True
#     )
    
#     st.write('### Acoustic Signature Analysis')
    
#     # Pass the correct file reference so matplotlib saves the image with the correct name
#     fig = visualize_npy_spectrogram(log_mel, save_reference)
#     st.pyplot(fig)

#     done_button = st.button(
#         "Done",
#         key="done_action",
#         use_container_width=True
#     )

#     if done_button:
#         if "classification_result" in st.session_state:
#             del st.session_state.classification_result
#         st.rerun()


# # --- Setup & UI

# # Call to integrate Tailwind
# tw.initialize_tailwind()

# if "classification_result" not in st.session_state:
   
#      with st.container(border=True, width=680, height=430):
#         st.write("CNN-based EggCrack Detection")
#         col_left, col_right = st.columns([3,2])

#         # LEFT SIDE OF THE CONTAINER (upload area)
#         with col_left:
#             with st.container(border=True, width=500, height=260):
#                 # Placeholders
#                 image_spot = st.empty()
#                 text_spot = st.empty()

#                 # Call the uploader (define 'audio_file')
#                 audio_file = st.file_uploader(
#                     "uploader",
#                     type=["mp3","wav","ogg"],
#                     label_visibility="collapsed"
#                 )

#                 # Upload file (Uploader)
#                 if audio_file is None:
#                     with image_spot.container():
#                         sub1, sub2, sub3 = st.columns([2, 2, 1])
#                         # Mic Image
#                         sub2.image("assets/mic_plus.svg", width=60)
#                 else:
#                     with image_spot.container():
#                         sub1, sub2, sub3 = st.columns([2, 4, 1])
#                         # Show audio player if a file is uploaded
#                         sub2.image("assets/waveform.svg", width=180)
#                         text_spot.markdown(f"<p style='text-align:center; color:#3772a5;'>{audio_file.name}</p>", unsafe_allow_html=True)

#                 # Show audio player if a file is uploaded (Upload done)
#                 if audio_file is not None:
#                     st.audio(audio_file)
                    

#         # RIGHT SIDE OF THE CONTAINER (radio buttons, detect button)
#         with col_right:
            
#             # RADIO BUTTONS
#             st.write("**Please select a model:**")
#             model_selected_btn = st.radio(
#                 "Model Selection",
#                 ["regnet_y_800mf_hybrid", 
#                 "regnet_y_800mf_all", 
#                 "regnet_y_800mf_audio",
#                 "shufflenet_v2_no",
#                 "shufflenet_v2_audio"],
#                 index=None
#             )

#             # HARDWARE START BUTTON
#             # hardware_btn = st.button(
#             #     "Tap",
#             #     key="auto_hardware_action"
#             # )

#             # DETECT BUTTON
#             detect_button = st.button(
#                 "Detect Cracks", 
#                 key="detect_action"
#             )
#             if detect_button:
#                 # Check if button was clicked
#                 if model_selected_btn is None: 
#                     st.warning("Choose a model before proceeding", icon="⚠️")
#                     # if no model selected
                   

#                     # if file upload and model are selected, proceed with detection
#                 else: 
#                     with st.spinner("Analysing Tapping... Recording Acoustic Response...", show_time=True):
#                         # Get the file path from the mapping dictionary
#                         # selected_path = MODEL_PATHS[model_selected_btn]
#                         # selected_model = selected_path.split("/")
#                         # selected_model = selected_model[1].split('_') 
#                         try:
#                             # 1. Trigger rig: live_wav_file will hold the path string (e.g., 'captured_audio.wav')
#                             live_wav_file, log_mel_matrix = trigger_hardware()

#                             # 2. Get the correct model paths and keys
#                             selected_path = MODEL_PATHS[model_selected_btn] 
                            
#                             model_key = ""
#                             if "regnet" in model_selected_btn.lower(): model_key = "regnet_y"
#                             elif "efficientnet" in model_selected_btn.lower(): model_key = "efficientnet_b0"
#                             elif "mobilenet" in model_selected_btn.lower(): model_key = "mobilenet_v3"
#                             elif "shufflenet" in model_selected_btn.lower(): model_key = "shufflenet_v2"

#                             # 3. Preprocess the newly recorded hardware audio file
#                             processed_data, log_mel = preprocess_audio(live_wav_file)

#                             # 4. Run inference
#                             prediction_result = get_prediction(selected_path, processed_data, model_key)

#                             time.sleep(3)
#                             st.success("Analysis Complete!")
#                             st.session_state.classification_result = prediction_result

#                             # 5. FIX: Pass the actual recorded file path straight to the dialog window
#                             show_result(prediction_result, log_mel, recorded_file=live_wav_file)

#                         except Exception as e:
#                             st.error(f"Error loading model: {e}")
                                                    
            
# # if no file upload
#     # if not audio_file:
#     #     st.warning("Choose an audio file to detect", icon="⚠️")




