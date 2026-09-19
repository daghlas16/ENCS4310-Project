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


# Table 1.1 from the assignment: a case tone plus one tone from each group.
CASE_FREQS = [100, 200]
LOW_FREQS = [400, 600, 1000]
MID_FREQS = [800, 1200, 2000]
HIGH_FREQS = [1600, 2400, 4000]

# Build reverse mapping directly out of get_frequencies dynamically.
DECODER_MAP = {}
for char in string.ascii_uppercase + " ":
    f_case, f_low, f_mid, f_high = get_frequencies(char)
    # Map frequency combinations back to the base character
    DECODER_MAP[(f_low, f_mid, f_high)] = char

# The table used by the doctor's test1.wav: three tones and no case tone.
# The frequencies were measured with the FFT; the letter order follows the same
# rule as Table 1.1 (low changes slowest, high fastest, then space last).
OLD_LOW_FREQS = [400, 600, 800]
OLD_MID_FREQS = [1000, 1200, 1500]
OLD_HIGH_FREQS = [2000, 3000, 4000]

OLD_DECODER_MAP = {}
symbols = string.ascii_uppercase + " "
position = 0
for f_low in OLD_LOW_FREQS:
    for f_mid in OLD_MID_FREQS:
        for f_high in OLD_HIGH_FREQS:
            OLD_DECODER_MAP[(f_low, f_mid, f_high)] = symbols[position]
            position += 1

# name: (low group, middle group, high group, map, has a case tone?)
TABLES = {
    "Table 1.1 (4 tones)": (LOW_FREQS, MID_FREQS, HIGH_FREQS, DECODER_MAP, True),
    "test1 table (3 tones)": (OLD_LOW_FREQS, OLD_MID_FREQS, OLD_HIGH_FREQS, OLD_DECODER_MAP, False),
}

# One filter for every frequency that appears in either table.
ALL_FREQS = sorted(set(
    CASE_FREQS + LOW_FREQS + MID_FREQS + HIGH_FREQS
    + OLD_LOW_FREQS + OLD_MID_FREQS + OLD_HIGH_FREQS
))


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
        user_input = input("Enter WAV file path: ").strip()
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
# SILENCE HANDLING
# =====================================================================
def find_sound_runs(samples, threshold=0.01, min_gap=40):
    """Return (start, end) of every stretch of sound; silence is skipped."""
    loud_positions = np.flatnonzero(np.abs(samples) > threshold)
    if len(loud_positions) == 0:
        return []

    # A quiet stretch longer than min_gap samples (5 ms) is real silence;
    # shorter dips are just the tones crossing zero.
    runs = []
    run_start = loud_positions[0]
    previous = loud_positions[0]
    for position in loud_positions[1:]:
        if position - previous > min_gap:
            runs.append((run_start, previous + 1))
            run_start = position
        previous = position
    runs.append((run_start, previous + 1))
    return runs


def split_into_frames(audio_samples):
    """Cut every stretch of sound into 320-sample frames, skipping silence."""
    frames = []
    for start, end in find_sound_runs(audio_samples):
        # How many whole characters fit in this stretch of sound?
        count = round((end - start) / SAMPLES_PER_CHARACTER)
        if count == 0:
            continue   # a click shorter than half a character

        # Edges can be a few samples off (filter ringing, sine starting at 0),
        # so centre the frames on the stretch.
        extra = (end - start) - count * SAMPLES_PER_CHARACTER
        start = start + extra // 2
        start = max(0, min(start, len(audio_samples) - count * SAMPLES_PER_CHARACTER))

        for k in range(count):
            first = start + k * SAMPLES_PER_CHARACTER
            frames.append(audio_samples[first:first + SAMPLES_PER_CHARACTER])
    return frames


# =====================================================================
# REUSABLE FILTER DECODER LOGIC
# =====================================================================
def design_resonator_bank(r=0.98):
    """Generates one normalized second-order IIR bandpass filter per frequency."""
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


def decode_frames(frame_energies, table):
    """Decode every frame with one table; also return how well the table fits."""
    low_freqs, mid_freqs, high_freqs, decoder_map, has_case = table
    decoded_string = []
    total_fit = 0.0

    for energies, frame_energy in frame_energies:
        detected_low = choose_strongest_frequency(energies, low_freqs)
        detected_mid = choose_strongest_frequency(energies, mid_freqs)
        detected_high = choose_strongest_frequency(energies, high_freqs)
        detected = [detected_low, detected_mid, detected_high]

        if has_case:
            detected_case = choose_strongest_frequency(energies, CASE_FREQS)
            detected.append(detected_case)
            character = frequencies_to_character(
                detected_case, detected_low, detected_mid, detected_high
            )
        else:
            # This table has no case tone, so every letter stays uppercase.
            character = decoder_map.get((detected_low, detected_mid, detected_high), "?")
        decoded_string.append(character)

        # Fit = share of the frame's energy explained by the chosen tones.
        # Close to 1.0 for the right table, clearly lower for the wrong one.
        total_fit += sum(energies[f] for f in detected) / frame_energy

    return "".join(decoded_string), total_fit / len(frame_energies)


def decode_with_filters(audio_samples, filter_bank):
    """Skip silence, filter every 40 ms frame, and decode with the best table."""
    frames = split_into_frames(audio_samples)
    if len(frames) == 0:
        return "", None

    # Filter each frame with every filter once and remember the output energies.
    frame_energies = []
    for frame in frames:
        energies = {}
        for f, (b, a) in filter_bank.items():
            filtered_frame = signal.lfilter(b, a, frame)
            energies[f] = np.sum(filtered_frame**2)
        frame_energies.append((energies, np.sum(frame**2)))

    # Try both tables and keep the one that explains the signal best.
    best_text, best_name, best_fit = "", None, -1.0
    for name, table in TABLES.items():
        text, fit = decode_frames(frame_energies, table)
        print(f"  {name}: fit {fit:.2f} -> '{text}'")
        if fit > best_fit:
            best_text, best_name, best_fit = text, name, fit

    return best_text, best_name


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
        recovered_text, table_name = decode_with_filters(audio_data, bank)

        print("\n--- Part Two: Filter Bank Decoder Result ---")
        print(f"Table used: {table_name}")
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