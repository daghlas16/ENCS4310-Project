"""FFT decoder for the signals described in the DSP project."""

import string
import sys
import wave
from pathlib import Path

import numpy as np


# Find the main project folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Allow Python to import files from the project folder.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


try:
    # Use the frequency table from the encoder.
    from encoder.frequency_table import get_frequencies

except ModuleNotFoundError:
    # Use this table if frequency_table.py cannot be imported.
    LETTER_TABLE = {
        "A": (400, 800, 1600),
        "B": (400, 800, 2400),
        "C": (400, 800, 4000),
        "D": (400, 1200, 1600),
        "E": (400, 1200, 2400),
        "F": (400, 1200, 4000),
        "G": (400, 2000, 1600),
        "H": (400, 2000, 2400),
        "I": (400, 2000, 4000),
        "J": (600, 800, 1600),
        "K": (600, 800, 2400),
        "L": (600, 800, 4000),
        "M": (600, 1200, 1600),
        "N": (600, 1200, 2400),
        "O": (600, 1200, 4000),
        "P": (600, 2000, 1600),
        "Q": (600, 2000, 2400),
        "R": (600, 2000, 4000),
        "S": (1000, 800, 1600),
        "T": (1000, 800, 2400),
        "U": (1000, 800, 4000),
        "V": (1000, 1200, 1600),
        "W": (1000, 1200, 2400),
        "X": (1000, 1200, 4000),
        "Y": (1000, 2000, 1600),
        "Z": (1000, 2000, 2400),
    }

    def get_frequencies(character):
        """Return the four frequencies used for one character."""

        if character == " ":
            return 100, 1000, 2000, 4000

        low, middle, high = LETTER_TABLE[character.upper()]
        case = 200 if character.isupper() else 100

        return case, low, middle, high


# Each character has a duration of 40 ms.
CHARACTER_DURATION = 0.040

# Store the possible frequencies in each group.
CASE_FREQS = (100, 200)
LOW_FREQS = (400, 600, 1000)
MIDDLE_FREQS = (800, 1200, 2000)
HIGH_FREQS = (1600, 2400, 4000)


# Convert the three letter frequencies back into a character.
DECODER_MAP = {}

for letter in string.ascii_uppercase + " ":
    case, low, middle, high = get_frequencies(letter)
    DECODER_MAP[(low, middle, high)] = letter


def read_wav(filename):
    """Read a WAV file and return its samples and sampling frequency."""

    with wave.open(str(filename), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()

        # Reject unsupported WAV formats.
        if channels != 1:
            raise ValueError("The WAV file must be mono.")

        if sample_width != 2:
            raise ValueError("The WAV file must use 16-bit samples.")

        if compression != "NONE":
            raise ValueError("The WAV file must be uncompressed PCM.")

        # At least 8000 Hz is needed to represent the 4000 Hz tone.
        if sample_rate < 8000:
            raise ValueError(
                "The sampling frequency must be at least 8000 Hz."
            )

        frames = wav_file.readframes(wav_file.getnframes())

    # Convert signed 16-bit samples into decimal values.
    samples = (
        np.frombuffer(frames, dtype="<i2").astype(float)
        / 32768.0
    )

    return samples, sample_rate


def amplitude_at(
    spectrum,
    frequency,
    sample_count,
    sample_rate
):
    """Get the FFT amplitude at one project frequency."""

    # Find the FFT bin that belongs to the frequency.
    bin_number = int(round(
        frequency * sample_count / sample_rate
    ))

    return spectrum[bin_number]


def strongest_frequency(
    spectrum,
    choices,
    sample_count,
    sample_rate
):
    """Find the strongest frequency in one frequency group."""

    strengths = sorted(
        (
            (
                frequency,
                amplitude_at(
                    spectrum,
                    frequency,
                    sample_count,
                    sample_rate
                )
            )
            for frequency in choices
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    # The first item has the largest amplitude.
    winner, largest = strengths[0]

    # Get the amplitude of the second strongest frequency.
    second_largest = strengths[1][1]

    # Compare the strongest and second strongest frequencies.
    confidence = largest / (second_largest + 1e-15)

    return winner, largest, confidence


def decode_frame(frame, sample_rate):
    """Decode one 40 ms character frame."""

    sample_count = len(frame)

    # Calculate the one-sided FFT magnitude.
    spectrum = np.abs(np.fft.rfft(frame)) / sample_count

    # Do not double the DC or Nyquist bins.
    spectrum[1:-1] *= 2

    # Find the strongest frequency in every group.
    case, case_strength, case_confidence = strongest_frequency(
        spectrum,
        CASE_FREQS,
        sample_count,
        sample_rate
    )

    low, low_strength, low_confidence = strongest_frequency(
        spectrum,
        LOW_FREQS,
        sample_count,
        sample_rate
    )

    middle, middle_strength, middle_confidence = strongest_frequency(
        spectrum,
        MIDDLE_FREQS,
        sample_count,
        sample_rate
    )

    high, high_strength, high_confidence = strongest_frequency(
        spectrum,
        HIGH_FREQS,
        sample_count,
        sample_rate
    )

    # Use the three letter frequencies to find the character.
    letter = DECODER_MAP.get(
        (low, middle, high),
        "?"
    )

    # A space does not use uppercase or lowercase.
    if letter == " ":
        decoded_character = " "

    elif letter == "?":
        decoded_character = "?"

    # Use the case frequency for letters.
    elif case == 200:
        decoded_character = letter.upper()

    else:
        decoded_character = letter.lower()

    # Estimate the background level in the spectrum.
    noise_floor = float(np.median(spectrum))

    # Use the smallest confidence from the four groups.
    smallest_confidence = min(
        case_confidence,
        low_confidence,
        middle_confidence,
        high_confidence,
    )

    # Compare the weakest selected tone with the background level.
    smallest_tone_to_noise = min(
        case_strength,
        low_strength,
        middle_strength,
        high_strength,
    ) / (noise_floor + 1e-15)

    information = (
        f"confidence={smallest_confidence:.2f}, "
        f"tone/noise={smallest_tone_to_noise:.2f}"
    )

    return decoded_character, information


def decode_wav(filename, show_details=False):
    """Divide a WAV file into 40 ms frames and decode them."""

    samples, sample_rate = read_wav(filename)

    if len(samples) == 0:
        raise ValueError("The WAV file is empty.")

    # Calculate the number of samples in 40 ms.
    #
    # At 8000 Hz:  8000 × 0.040 = 320 samples.
    # At 44000 Hz: 44000 × 0.040 = 1760 samples.
    samples_per_character = int(round(
        sample_rate * CHARACTER_DURATION
    ))

    # Keep only complete character frames.
    complete_samples = (
        len(samples) // samples_per_character
    ) * samples_per_character

    if complete_samples == 0:
        raise ValueError(
            "The WAV file does not contain a complete character."
        )

    # Ignore a small incomplete part at the end.
    if complete_samples != len(samples):
        extra_samples = len(samples) - complete_samples

        print(
            f"Warning: Ignoring {extra_samples} "
            "extra samples at the end."
        )

        samples = samples[:complete_samples]

    decoded = ""

    # Read and decode one 40 ms frame at a time.
    for number, start in enumerate(
        range(0, len(samples), samples_per_character),
        start=1
    ):
        frame = samples[
            start:start + samples_per_character
        ]

        character, information = decode_frame(
            frame,
            sample_rate
        )

        decoded += character

        if show_details:
            label = (
                "SPACE"
                if character == " "
                else repr(character)
            )

            print(
                f"Frame {number}: "
                f"{label}, {information}"
            )

    return decoded


def calculate_accuracy(original_text, decoded_text):
    """Calculate the percentage of correctly decoded characters."""

    if original_text == "":
        raise ValueError(
            "The original text cannot be empty."
        )

    correct = 0

    # Compare the two strings one character at a time.
    for index in range(len(original_text)):
        if (
            index < len(decoded_text)
            and original_text[index] == decoded_text[index]
        ):
            correct += 1

    accuracy = correct / len(original_text) * 100

    return correct, accuracy


def main():
    """Ask for a WAV file and decode it."""

    filename = input(
        "Enter the WAV filename: "
    ).strip()

    if not filename:
        print("Error: Enter a WAV filename.")
        return

    try:
        decoded = decode_wav(
            filename,
            show_details=True
        )

        print()
        print("Decoded string:", repr(decoded))

    except (OSError, ValueError, wave.Error) as error:
        print("Error:", error)


if __name__ == "__main__":
    main()