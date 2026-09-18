import importlib.util
import math
from pathlib import Path
import string
import wave
import numpy as np
from scipy import signal


# The shared frequency table lives in encoder/, while this decoder lives in decoder/.
PROJECT_DIR = Path(__file__).resolve().parents[1]
ENCODER_DIR = PROJECT_DIR / "encoder"
FREQUENCY_TABLE_PATH = ENCODER_DIR / "frequency_table.py"

# Load frequency_table.py by path, so the code still works if another student
# has the project in a different folder on their computer.
frequency_table_spec = importlib.util.spec_from_file_location(
    "frequency_table",
    FREQUENCY_TABLE_PATH,
)
if frequency_table_spec is None or frequency_table_spec.loader is None:
    raise ImportError(f"Could not load {FREQUENCY_TABLE_PATH}")

frequency_table = importlib.util.module_from_spec(frequency_table_spec)
frequency_table_spec.loader.exec_module(frequency_table)

SAMPLE_RATE = frequency_table.SAMPLE_RATE
SAMPLES_PER_CHARACTER = frequency_table.SAMPLES_PER_CHARACTER
get_frequencies = frequency_table.get_frequencies


WAV_TARGET = PROJECT_DIR / "encoded.wav"


def resolve_wav_path(filename="encoded.wav"):
    """Return an absolute WAV path, using the project folder for relative names."""
    wav_path = Path(filename)
    if not wav_path.is_absolute():
        wav_path = PROJECT_DIR / wav_path
    return wav_path


def read_wav_file(filename="encoded.wav"):
    """Read a WAV file, automatically handling rate conversion (resampling) and channel mixdown."""
    wav_path = resolve_wav_path(filename)

    with wave.open(str(wav_path), "rb") as wav_file:
        file_sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frames = wav_file.readframes(wav_file.getnframes())

    # Parse raw bytes based on bit depth
    if sample_width == 1:
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(float) - 128) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(float) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(frames, dtype="<i4").astype(float) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sample_width * 8}-bit PCM.")

    # Multi-channel to mono conversion
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    # Perform polyphase Interpolation & Decimation if sampling rate differs from target
    if file_sample_rate != SAMPLE_RATE:
        gcd = math.gcd(file_sample_rate, SAMPLE_RATE)
        up_factor = SAMPLE_RATE // gcd       # Interpolation factor
        down_factor = file_sample_rate // gcd  # Decimation factor

        print(
            f"Resampling audio from {file_sample_rate} Hz to {SAMPLE_RATE} Hz "
            f"(Interpolation: x{up_factor}, Decimation: /{down_factor})..."
        )
        samples = signal.resample_poly(samples, up_factor, down_factor)

    return samples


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


def choose_strongest_frequency(energies, frequency_group):
    """Pick the frequency with the largest measured output in one group."""
    return frequency_group[np.argmax([energies[f] for f in frequency_group])]


def frequencies_to_character(case_freq, low_freq, mid_freq, high_freq):
    """Convert the detected frequencies for one segment into one character."""
    base_char = DECODER_MAP.get((low_freq, mid_freq, high_freq))

    if base_char is None:
        return "?"
    if base_char == " ":
        return " "
    if case_freq == 200:
        return base_char.upper()
    return base_char.lower()


def calculate_accuracy(decoded_text, expected_text):
    """Return character accuracy compared with a known original string."""
    if expected_text == "":
        raise ValueError("Expected text cannot be empty when calculating accuracy.")

    correct = 0
    for index, expected_char in enumerate(expected_text):
        if index < len(decoded_text) and decoded_text[index] == expected_char:
            correct += 1

    return correct / len(expected_text)


def ask_for_wav_path():
    """Ask for the WAV file path, defaulting to encoded.wav in the project folder."""
    try:
        user_input = input("Enter WAV file path [encoded.wav]: ").strip()
    except EOFError:
        user_input = ""

    if user_input == "":
        return WAV_TARGET
    return resolve_wav_path(user_input)


def ask_for_expected_text():
    """Ask for optional original text so accuracy can be reported during testing."""
    try:
        return input("Enter original text for accuracy test, or press Enter to skip: ")
    except EOFError:
        return ""


# =====================================================================
# REUSABLE FILTER DECODER LOGIC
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
            energies[f] = np.sum(filtered_frame**2)

        # Select peak-energy frequency in each independent category pool
        detected_case = choose_strongest_frequency(energies, CASE_FREQS)
        detected_low = choose_strongest_frequency(energies, LOW_FREQS)
        detected_mid = choose_strongest_frequency(energies, MID_FREQS)
        detected_high = choose_strongest_frequency(energies, HIGH_FREQS)

        # Spaces ignore case; letters use 200 Hz for uppercase and 100 Hz for lowercase.
        decoded_string.append(
            frequencies_to_character(
                detected_case,
                detected_low,
                detected_mid,
                detected_high,
            )
        )

    return "".join(decoded_string)


def main():
    """Run the filter-bank decoder from the command line."""
    wav_path = ask_for_wav_path()
    print(f"Targeting audio file at: {wav_path.resolve()}")

    if not wav_path.exists():
        print(f"\nError: Could not locate '{wav_path.name}' inside: {wav_path.parent.resolve()}")
        print("Please verify your encoder script successfully ran and generated the file.")
        return 1

    try:
        audio_data = read_wav_file(wav_path)
        bank = design_resonator_bank(r=0.98)
        recovered_text = decode_with_filters(audio_data, bank)

        print("\n--- Part Two: Filter Bank Decoder Result ---")
        print(f"Decoded String: '{recovered_text}'")

        expected_text = ask_for_expected_text()
        if expected_text != "":
            accuracy = calculate_accuracy(recovered_text, expected_text)
            print(f"Filter Bank Accuracy: {accuracy:.2%}")
    except (OSError, ValueError, wave.Error) as error:
        print(f"Error: {error}")
        return 1

    return 0


# =====================================================================
# EXECUTION ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    raise SystemExit(main())