"""FFT decoder for the signals mentioned in the DSP project."""

import string
import sys
import wave
from pathlib import Path

import numpy as np


# Find the main project folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]

# import files from the encoder folder
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


try:
    # use frequency table in encoder
    from encoder.frequency_table import (
        SAMPLE_RATE,
        SAMPLES_PER_CHARACTER,
        get_frequencies,
    )

except ModuleNotFoundError:
    # ue these values if the encoder table cannot be imported
    SAMPLE_RATE = 8000
    SAMPLES_PER_CHARACTER = 320

    # sore the three letter frequencies for every uppercase letter
    LETTER_TABLE = {
        "A": (400, 800, 1600), "B": (400, 800, 2400),
        "C": (400, 800, 4000), "D": (400, 1200, 1600),
        "E": (400, 1200, 2400), "F": (400, 1200, 4000),
        "G": (400, 2000, 1600), "H": (400, 2000, 2400),
        "I": (400, 2000, 4000), "J": (600, 800, 1600),
        "K": (600, 800, 2400), "L": (600, 800, 4000),
        "M": (600, 1200, 1600), "N": (600, 1200, 2400),
        "O": (600, 1200, 4000), "P": (600, 2000, 1600),
        "Q": (600, 2000, 2400), "R": (600, 2000, 4000),
        "S": (1000, 800, 1600), "T": (1000, 800, 2400),
        "U": (1000, 800, 4000), "V": (1000, 1200, 1600),
        "W": (1000, 1200, 2400), "X": (1000, 1200, 4000),
        "Y": (1000, 2000, 1600), "Z": (1000, 2000, 2400),
    }

    def get_frequencies(character):
        #return the four frequencies used for a space character 
        if character == " ":
            return 100, 1000, 2000, 4000

        # generate the three frequencies that identify the letter
        low, middle, high = LETTER_TABLE[character.upper()]

        #  200 Hz -> uppercase and 100 Hz -> lowercase
        case = 200 if character.isupper() else 100

        return case, low, middle, high


# Store the possible frequencies in each group
CASE_FREQS = (100, 200)
LOW_FREQS = (400, 600, 1000)
MIDDLE_FREQS = (800, 1200, 2000)
HIGH_FREQS = (1600, 2400, 4000)


# convert the three frequencies back into its coreesponding letter.
DECODER_MAP = {}

for letter in string.ascii_uppercase + " ":
    case, low, middle, high = get_frequencies(letter)
    DECODER_MAP[(low, middle, high)] = letter


def read_wav(filename):
    """Read the WAV file and return its samples."""

    # Open the WAV file and check its format, and reject andy invalid files or formats.
    with wave.open(str(filename), "rb") as wav_file:
        if wav_file.getframerate() != SAMPLE_RATE:
            raise ValueError("The sampling frequency must be 8000 Hz.")

        if wav_file.getnchannels() != 1:
            raise ValueError("The WAV file must be mono.")

        if wav_file.getsampwidth() != 2:
            raise ValueError("The WAV file must use 16-bit samples.")

        if wav_file.getcomptype() != "NONE":
            raise ValueError("The WAV file must be uncompressed PCM.")

        # Read all samples from the file.
        frames = wav_file.readframes(wav_file.getnframes())

    # Convert the samples into decimal values.
    return np.frombuffer(frames, dtype="<i2").astype(float) / 32768.0


def amplitude_at(spectrum, frequency):
    """Get the amplitude of one frequency from the FFT."""

    # Find the FFT bin that belongs to this frequency.
    bin_number = int(
        frequency * SAMPLES_PER_CHARACTER / SAMPLE_RATE
    )

    return spectrum[bin_number]


def strongest_frequency(spectrum, choices):
    """Find the strongest frequency from one frequency group."""

    # Get the amplitude of every possible frequency.
    strengths = sorted(
        (
            (frequency, amplitude_at(spectrum, frequency))
            for frequency in choices
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    # The first item has the largest amplitude.
    winner, largest = strengths[0]

    # Get the second largest amplitude.
    second_largest = strengths[1][1]

    # Compare the largest amplitude with the second largest one.
    confidence = largest / (second_largest + 1e-15)

    return winner, largest, confidence


def decode_frame(frame):
    """Decode one 40 ms character frame."""

    # Calculate the FFT magnitude of the frame.
    spectrum = np.abs(np.fft.rfft(frame)) / len(frame)

    # Double the amplitudes except for DC and 4000 Hz.
    spectrum[1:-1] *= 2

    # Find the strongest frequency in every group.
    case, case_strength, case_confidence = strongest_frequency(
        spectrum,
        CASE_FREQS
    )

    low, low_strength, low_confidence = strongest_frequency(
        spectrum,
        LOW_FREQS
    )

    middle, middle_strength, middle_confidence = strongest_frequency(
        spectrum,
        MIDDLE_FREQS
    )

    high, high_strength, high_confidence = strongest_frequency(
        spectrum,
        HIGH_FREQS
    )

    # Use the three letter frequencies to find the character
    letter = DECODER_MAP.get((low, middle, high), "?")

    # A space does not need uppercase or lowercase.
    if letter == " ":
        decoded_character = " "

    # Use a question mark -> unknown.
    elif letter == "?":
        decoded_character = "?"

    # Use the case frequency to choose uppercase or lowercase.
    else:
        decoded_character = letter if case == 200 else letter.lower()

   
    noise_floor = float(np.median(spectrum))

    # Keep the smallest confidence from the four groups.
    smallest_confidence = min(
        case_confidence,
        low_confidence,
        middle_confidence,
        high_confidence,
    )

    # Compare the weakest detected tone with the background level.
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
    """Divide the WAV file into frames and decode each frame."""

    # Read all samples from the WAV file.
    samples = read_wav(filename)

    # Make sure the file contains samples.
    if len(samples) == 0:
        raise ValueError("The WAV file is empty.")

    # Every character must contain exactly 320 samples.
    if len(samples) % SAMPLES_PER_CHARACTER != 0:
        raise ValueError(
            "The number of samples must be a multiple of 320."
        )

    decoded = ""

    # Take one 320-sample frame at a time.
    for number, start in enumerate(
        range(0, len(samples), SAMPLES_PER_CHARACTER),
        start=1
    ):
        frame = samples[
            start:start + SAMPLES_PER_CHARACTER
        ]

        # Decode the current frame.
        character, information = decode_frame(frame)

        # Add the character to the final string.
        decoded += character

        # Print the details if the user requested them.
        if show_details:
            label = "SPACE" if character == " " else repr(character)
            print(f"Frame {number}: {label}, {information}")

    return decoded


def calculate_accuracy(original_text, decoded_text):
    """Calculate the decoding accuracy."""

    if original_text == "":
        raise ValueError("The original text cannot be empty.")

    correct = 0

    # Compare the original and decoded characters one by one.
    for index in range(len(original_text)):
        if (
            index < len(decoded_text)
            and original_text[index] == decoded_text[index]
        ):
            correct += 1

    # Calculate the percentage of correct characters.
    accuracy = correct / len(original_text) * 100

    return correct, accuracy


def main():
    # Ask the user to enter the WAV filename.
    filename = input("Enter the WAV filename: ").strip()

    if not filename:
        print("Error: Enter a WAV filename.")
        return

    try:
        # Decode the file and print each frame.
        decoded = decode_wav(filename, show_details=True)

        print()
        print("Decoded string:", repr(decoded))

    except (OSError, ValueError, wave.Error) as error:
        print("Error:", error)


# Run main only when this file is executed directly.
if __name__ == "__main__":
    main()