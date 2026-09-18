"""FFT decoder for the clean signals described in the DSP assignment."""

import string
import sys
import wave
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


try:
    from encoder.frequency_table import (
        SAMPLE_RATE,
        SAMPLES_PER_CHARACTER,
        get_frequencies,
    )

except ModuleNotFoundError:
    # Fallback values if the encoder module cannot be imported.
    SAMPLE_RATE = 8000
    SAMPLES_PER_CHARACTER = 320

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
        """Return the case, low, middle, and high frequencies."""

        if character == " ":
            return 100, 1000, 2000, 4000

        low, middle, high = LETTER_TABLE[character.upper()]

        case = 200 if character.isupper() else 100

        return case, low, middle, high


# Frequency groups used by the assignment.
CASE_FREQS = (100, 200)
LOW_FREQS = (400, 600, 1000)
MIDDLE_FREQS = (800, 1200, 2000)
HIGH_FREQS = (1600, 2400, 4000)


# Build the decoder map.
# The case frequency is handled separately.
DECODER_MAP = {}

for letter in string.ascii_uppercase + " ":
    case, low, middle, high = get_frequencies(letter)

    DECODER_MAP[(low, middle, high)] = letter


def resample_signal(samples, original_rate, target_rate):
    """
    Resample an audio signal using linear interpolation.

    Parameters:
        samples: Original audio samples.
        original_rate: Original sampling rate in Hz.
        target_rate: Desired sampling rate in Hz.

    Returns:
        Resampled audio signal.
    """

    if original_rate == target_rate:
        return samples

    if len(samples) == 0:
        return samples

    # Original sample positions in seconds.
    original_times = np.arange(len(samples)) / original_rate

    # Duration of the original signal.
    duration = len(samples) / original_rate

    # Number of samples needed at the target sampling rate.
    new_length = round(duration * target_rate)

    # New sample positions in seconds.
    new_times = np.arange(new_length) / target_rate

    # Linear interpolation.
    resampled = np.interp(
        new_times,
        original_times,
        samples,
    )

    return resampled


def read_wav(filename):
    """
    Read a mono, 16-bit WAV file and resample it to 8000 Hz.
    """

    with wave.open(str(filename), "rb") as wav_file:
        original_rate = wav_file.getframerate()

        if wav_file.getnchannels() != 1:
            raise ValueError("The WAV file must be mono.")

        if wav_file.getsampwidth() != 2:
            raise ValueError("The WAV file must use 16-bit samples.")

        if wav_file.getcomptype() != "NONE":
            raise ValueError("The WAV file must be uncompressed PCM.")

        frames = wav_file.readframes(
            wav_file.getnframes()
        )

    # Convert 16-bit PCM samples to floating-point values.
    samples = (
        np.frombuffer(
            frames,
            dtype="<i2",
        ).astype(float)
        / 32768.0
    )

    print(f"Original sampling rate: {original_rate} Hz")

    # Resample if the original sampling rate is not 8000 Hz.
    if original_rate != SAMPLE_RATE:
        samples = resample_signal(
            samples,
            original_rate,
            SAMPLE_RATE,
        )

        print(
            f"Resampled from {original_rate} Hz "
            f"to {SAMPLE_RATE} Hz"
        )

    print(f"Total samples after resampling: {len(samples)}")

    return samples


def amplitude_at(spectrum, frequency):
    """
    Return the FFT amplitude at an exact assignment frequency.
    """

    bin_number = int(
        frequency * SAMPLES_PER_CHARACTER / SAMPLE_RATE
    )

    return spectrum[bin_number]


def strongest_frequency(spectrum, choices):
    """
    Find the strongest frequency from a group of frequencies.
    """

    strengths = sorted(
        (
            (
                frequency,
                amplitude_at(spectrum, frequency),
            )
            for frequency in choices
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    winner, largest = strengths[0]

    second_largest = strengths[1][1]

    confidence = largest / (second_largest + 1e-15)

    return winner, largest, confidence


def decode_frame(frame):
    """
    Decode one 320-sample frame using FFT.
    """

    # Calculate the one-sided FFT spectrum.
    spectrum = (
        np.abs(np.fft.rfft(frame))
        / len(frame)
    )

    spectrum[1:-1] *= 2

    # Detect the case frequency.
    case, case_strength, case_confidence = (
        strongest_frequency(
            spectrum,
            CASE_FREQS,
        )
    )

    # Detect the low frequency.
    low, low_strength, low_confidence = (
        strongest_frequency(
            spectrum,
            LOW_FREQS,
        )
    )

    # Detect the middle frequency.
    middle, middle_strength, middle_confidence = (
        strongest_frequency(
            spectrum,
            MIDDLE_FREQS,
        )
    )

    # Detect the high frequency.
    high, high_strength, high_confidence = (
        strongest_frequency(
            spectrum,
            HIGH_FREQS,
        )
    )

    # Look up the detected three-frequency combination.
    letter = DECODER_MAP.get(
        (low, middle, high),
        "?",
    )

    # Apply uppercase or lowercase based on the case tone.
    if letter == " ":
        decoded_character = " "

    elif letter == "?":
        decoded_character = "?"

    else:
        if case == 200:
            decoded_character = letter
        else:
            decoded_character = letter.lower()

    # Estimate the noise floor.
    noise_floor = float(
        np.median(spectrum)
    )

    # Calculate the weakest confidence among the tones.
    smallest_confidence = min(
        case_confidence,
        low_confidence,
        middle_confidence,
        high_confidence,
    )

    # Calculate the weakest tone-to-noise ratio.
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
    """
    Decode the entire WAV file.
    """

    samples = read_wav(filename)

    if len(samples) == 0:
        raise ValueError("The WAV file is empty.")

    # Ensure the number of samples is a multiple of 320.
    remainder = len(samples) % SAMPLES_PER_CHARACTER

    if remainder != 0:
        print(
            f"Removing {remainder} samples "
            "to align with character frames."
        )

        samples = samples[:-remainder]

    decoded = ""

    # Process one character frame at a time.
    for number, start in enumerate(
        range(
            0,
            len(samples),
            SAMPLES_PER_CHARACTER,
        ),
        start=1,
    ):
        frame = samples[
            start:start + SAMPLES_PER_CHARACTER
        ]

        character, information = decode_frame(frame)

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
    """
    Calculate the percentage of correctly decoded
    character positions.
    """

    if original_text == "":
        raise ValueError(
            "The original text cannot be empty."
        )

    correct = 0

    for index in range(len(original_text)):
        if (
            index < len(decoded_text)
            and original_text[index]
            == decoded_text[index]
        ):
            correct += 1

    accuracy = (
        correct / len(original_text)
    ) * 100

    return correct, accuracy


def main():
    """
    Ask the user for a WAV filename and decode it.
    """

    filename = input(
        "Enter the WAV filename: "
    ).strip()

    if not filename:
        print(
            "Error: Enter a WAV filename."
        )

        return

    try:
        decoded = decode_wav(
            filename,
            show_details=True,
        )

        print()
        print(
            "Decoded string:",
            repr(decoded),
        )

    except (
        OSError,
        ValueError,
        wave.Error,
    ) as error:
        print(
            "Error:",
            error,
        )


if __name__ == "__main__":
    main()