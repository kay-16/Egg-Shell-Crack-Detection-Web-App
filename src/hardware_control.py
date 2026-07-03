import pyaudio
import wave
import serial
import time
import os

from . import logger
from . import visualize_lms
from . import filtering
from . import filename_utils   

# Auto-detect operating system to set correct port
if os.name == 'nt':
    TARGET_PORT = 'COM3' 
else:
    TARGET_PORT = '/dev/cu.usbmodemFX2348N1'

def send_signal(ser, signal):
    """Pass the active serial instance to write data safely"""
    ser.write(bytes(signal, 'utf-8'))
    time.sleep(0.05) # Small delay for stability


def trigger_hardware(tap_index=1):
    """
    Trigger one physical tap and record its audio.

    Parameters
    ----------
    tap_index : int
        1-based index of this tap in the current session (1–5).
        Used to generate unique filenames so recordings don't overwrite each other.

    Returns
    -------
    tuple[str, np.ndarray]
        (clean_wav_path, log_mel_spectrogram)
    """
    # PyAudio audio streaming parameter definitions
    CHUNK = 512
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 44100
    RECORD_SECONDS = 1.5

    # ── Filenames ──────────────────────────────────────────────────────────────
    # Base filename encodes egg metadata; tap_index is appended so each tap
    # produces its own separate .wav / cleaned .wav / .npy files.
    BASE_FILENAME = "egg100-5-cracked-1-p4-sv0"
    WAVE_OUTPUT_FILENAME = filename_utils.get_tap_filename(BASE_FILENAME, tap_index)

    CLEANED_WAV_FILENAME = filename_utils.get_cleaned_filename(WAVE_OUTPUT_FILENAME)
    CLEANED_NPY_FILENAME = filename_utils.get_npy_filename(CLEANED_WAV_FILENAME)
    METADATA = filename_utils.extract_metadata(BASE_FILENAME + ".wav")   # metadata comes from base, not tap copy

    p = pyaudio.PyAudio()
    stream = None
    wf = None
    arduino = None

    try:
        # 1. Open the serial connection dynamic-on-demand
        print(f"[Tap {tap_index}] Opening connection to Arduino on {TARGET_PORT}...")
        arduino = serial.Serial(port=TARGET_PORT, baudrate=115200, timeout=.1)
        time.sleep(2)  # Wait briefly for the connection to fully establish

        # 2. Alert Arduino to prepare
        send_signal(arduino, 'f')
        time.sleep(4)

        # Open audio stream
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )

        print(f"[Tap {tap_index}] Recording started...")
        frames = []

        # 3. Send the 's' signal to drop the physical tapper
        print(f"[Tap {tap_index}] Sending signal 's' to Arduino...")
        send_signal(arduino, 's')

        # Record audio response
        for i in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
            try:
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)
            except IOError:
                print(f"[Tap {tap_index}] Warning: Buffer overflow – continuing...")
                continue

        print(f"[Tap {tap_index}] Recording complete.")

        # Save the recorded audio file
        if frames:
            wf = wave.open(WAVE_OUTPUT_FILENAME, 'wb')
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(p.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(b''.join(frames))
            wf.close()

            # Log metadata to CSV
            logger.log_egg_data(METADATA, WAVE_OUTPUT_FILENAME)

            # High-pass filtering
            filtering.run_filtering(WAVE_OUTPUT_FILENAME, CLEANED_WAV_FILENAME)

            # Log-mel conversion + save .npy
            log_mel, sr = visualize_lms.convert_audio_to_logmel_npy(
                CLEANED_WAV_FILENAME, CLEANED_NPY_FILENAME
            )

            # Save spectrogram image (fires in backend; harmless in Streamlit)
            visualize_lms.visualize_npy_spectrogram(
                log_mel, filename=WAVE_OUTPUT_FILENAME, sr=sr
            )

            return CLEANED_WAV_FILENAME, log_mel
        else:
            raise Exception(f"[Tap {tap_index}] No audio data recorded.")

    finally:
        # ── Cleanup ───────────────────────────────────────────────────────────
        if stream is not None:
            try:
                if stream.is_active():
                    stream.stop_stream()
                stream.close()
            except Exception:
                pass

        if p is not None:
            try:
                p.terminate()
            except Exception:
                pass

        # Close serial port so it can be re-opened on the next tap
        if arduino is not None and arduino.is_open:
            try:
                arduino.close()
                print(f"[Tap {tap_index}] Serial connection closed cleanly.")
            except Exception:
                pass