import sys
from pathlib import Path
import wave
import string
import numpy as np
from scipy import signal


# The shared frequency table lives in encoder/, while this decoder lives in decoder/.
# Add the project folder to Python's import path so direct script runs can find encoder/.
PROJECT_DIR = Path(__file__).resolve().parents[1]
ENCODER_DIR = PROJECT_DIR / "encoder"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from encoder.frequency_table import SAMPLE_RATE, SAMPLES_PER_CHARACTER, get_frequencies  # noqa: E402


WAV_TARGET = PROJECT_DIR / "encoded.wav"


def read_wav_file(filename="encoded.wav"):
    """Read a project WAV file and return normalized samples between -1 and 1."""
    wav_path = Path(filename)
    if not wav_path.is_absolute():
        wav_path = PROJECT_DIR / wav_path

    # Read the WAV metadata first so we can reject files with the wrong format.
    with wave.open(str(wav_path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frames = wav_file.readframes(wav_file.getnframes())

    # The encoder creates mono, signed 16-bit PCM audio at 8000 Hz.
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {sample_rate} Hz.")
    if channels != 1:
        raise ValueError(f"Expected mono WAV, got {channels} channels.")
    if sample_width != 2:
        raise ValueError(f"Expected 16-bit WAV, got {sample_width * 8}-bit WAV.")

    # "<i2" means little-endian signed 16-bit integers, the standard PCM format here.
    return np.frombuffer(frames, dtype="<i2").astype(float) / 32767


# Each character contains one tone from each of these four frequency groups.
CASE_FREQS = [100, 200]
LOW_FREQS = [400, 600, 1000]
MID_FREQS = [800, 1200, 2000]
HIGH_FREQS = [1600, 2400, 4000]
ALL_FREQS = CASE_FREQS + LOW_FREQS + MID_FREQS + HIGH_FREQS

# Build reverse mapping directly out of get_frequencies dynamically.
DECODER_MAP = {}
for char in string.ascii_uppercase + " ":
    f_case, f_low, f_mid, f_high = get_frequencies(char)
    # Map frequency combinations back to the base character
    DECODER_MAP[(f_low, f_mid, f_high)] = char

# =====================================================================
# REUSEABLE FILTER DECODER LOGIC
# =====================================================================
def design_resonator_bank(r=0.98):
    """Generates a bank of 11 normalized second-order IIR bandpass filters."""
    filter_bank = {}
    for f in ALL_FREQS:
        # 4000 Hz is exactly the Nyquist frequency, so use a high-pass filter
        # instead of a normal resonator/band-pass design.
        if f == SAMPLE_RATE / 2:
            filter_bank[f] = signal.butter(
                4,
                3600,
                btype="highpass",
                fs=SAMPLE_RATE,
            )
            continue

        # Build a narrow resonator centered at the target frequency.
        # The radius r controls bandwidth: closer to 1 means narrower.
        omega = 2 * np.pi * f / SAMPLE_RATE
        zeros = [1, 0, -1]
        poles = [r * np.exp(1j * omega), r * np.exp(-1j * omega)]
        
        b, a = signal.zpk2tf(zeros, poles, 1.0)
        
        # Normalize peak magnitude to 0 dB at its target frequency
        _, h = signal.freqz(b, a, worN=[f], fs=SAMPLE_RATE)
        b = b / np.abs(h)
        
        filter_bank[f] = (b, a)
    return filter_bank

def decode_with_filters(audio_samples, filter_bank):
    """Slices the audio array into 40ms sections and detects frequencies."""
    decoded_string = []
    # Ignore any incomplete trailing samples because they cannot form a full character.
    num_characters = len(audio_samples) // SAMPLES_PER_CHARACTER
    
    for idx in range(num_characters):
        # Each encoded character occupies exactly 320 samples.
        start_sample = idx * SAMPLES_PER_CHARACTER
        frame = audio_samples[start_sample : start_sample + SAMPLES_PER_CHARACTER]
        
        # Filter the frame with every filter and measure output energy.
        energies = {}
        for f, (b, a) in filter_bank.items():
            filtered_frame = signal.lfilter(b, a, frame)
            energies[f] = np.sum(filtered_frame ** 2)
            
        # Select peak-energy frequency in each independent category pool
        detected_case = CASE_FREQS[np.argmax([energies[f] for f in CASE_FREQS])]
        detected_low = LOW_FREQS[np.argmax([energies[f] for f in LOW_FREQS])]
        detected_mid = MID_FREQS[np.argmax([energies[f] for f in MID_FREQS])]
        detected_high = HIGH_FREQS[np.argmax([energies[f] for f in HIGH_FREQS])]
        
        freq_tuple = (detected_low, detected_mid, detected_high)
        
        if freq_tuple in DECODER_MAP:
            base_char = DECODER_MAP[freq_tuple]
            
            # Spaces use the same three main frequencies regardless of case.
            # For letters, 200 Hz means uppercase and 100 Hz means lowercase.
            if base_char == ' ':
                decoded_string.append(' ')
            elif detected_case == 200:
                decoded_string.append(base_char.upper())
            else:
                decoded_string.append(base_char.lower())
        else:
            decoded_string.append('?') 
            
    return "".join(decoded_string)

# =====================================================================
# EXECUTION ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    print(f"Targeting audio file at: {WAV_TARGET.resolve()}")
    
    if WAV_TARGET.exists():
        audio_data = read_wav_file(WAV_TARGET)
        bank = design_resonator_bank(r=0.98)
        recovered_text = decode_with_filters(audio_data, bank)
        
        print("\n--- Part Two: Filter Bank Decoder Result ---")
        print(f"Decoded String: '{recovered_text}'")
    else:
        print(f"\nError: Could not locate 'encoded.wav' inside: {PROJECT_DIR.resolve()}")
        print("Please verify your encoder script successfully ran and generated the file.")