"""Decode the project's multi-frequency WAV files using a 320-point FFT.

Place this file at ``decoder/fft_decoder.py`` in the shared project.  Run it
from the project root with:

    py decoder/fft_decoder.py
    py decoder/fft_decoder.py encoded.wav
    py decoder/fft_decoder.py encoded.wav --expected "Hello World" --details
"""

from __future__ import annotations

import argparse
import string
import sys
import wave
from pathlib import Path

import numpy as np


# This file belongs in project/decoder/, while the shared table is in
# project/encoder/.  Adding the project folder allows direct script execution.
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from encoder.frequency_table import (  # noqa: E402
    SAMPLE_RATE,
    SAMPLES_PER_CHARACTER,
    get_frequencies,
)


# Every character contains one tone from each of these four independent groups.
CASE_FREQS = (100, 200)
LOW_FREQS = (400, 600, 1000)
MIDDLE_FREQS = (800, 1200, 2000)
HIGH_FREQS = (1600, 2400, 4000)


# Reverse the encoder table: three letter frequencies -> base character.
# Case is applied separately after the base character has been identified.
DECODER_MAP: dict[tuple[int, int, int], str] = {}
for _character in string.ascii_uppercase + " ":
    _case, _low, _middle, _high = get_frequencies(_character)
    DECODER_MAP[(_low, _middle, _high)] = _character


def resolve_wav_path(filename: str | Path) -> Path:
    """Find an absolute WAV path or a path relative to common project folders."""
    supplied_path = Path(filename).expanduser()
    if supplied_path.is_absolute():
        candidates = [supplied_path]
    else:
        candidates = [
            Path.cwd() / supplied_path,
            PROJECT_DIR / supplied_path,
            PROJECT_DIR / "encoder" / supplied_path,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(f"Could not find WAV file: {filename}")


def read_wav_file(filename: str | Path) -> np.ndarray:
    """Read a mono, 16-bit, 8000 Hz PCM WAV and return normalized samples."""
    wav_path = resolve_wav_path(filename)

    with wave.open(str(wav_path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()
        frames = wav_file.readframes(wav_file.getnframes())

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected a sample rate of {SAMPLE_RATE} Hz, got {sample_rate} Hz."
        )
    if channels != 1:
        raise ValueError(f"Expected mono audio, got {channels} channels.")
    if sample_width != 2:
        raise ValueError(
            f"Expected signed 16-bit samples, got {sample_width * 8}-bit samples."
        )
    if compression != "NONE":
        raise ValueError("Expected an uncompressed PCM WAV file.")

    # WAV PCM16 is stored as little-endian signed integers.  Dividing by 32768
    # maps the complete integer range into approximately [-1, 1).
    return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0


def calculate_spectrum(frame: np.ndarray) -> np.ndarray:
    """Return the correctly scaled one-sided magnitude spectrum of one frame."""
    frame = np.asarray(frame, dtype=np.float64)
    if frame.ndim != 1 or frame.size != SAMPLES_PER_CHARACTER:
        raise ValueError(
            f"Expected exactly {SAMPLES_PER_CHARACTER} samples in one frame."
        )
    if not np.all(np.isfinite(frame)):
        raise ValueError("The frame contains NaN or infinite values.")

    # rfft calculates the nonnegative-frequency half of the N-point DFT.
    magnitudes = np.abs(np.fft.rfft(frame)) / frame.size

    # Positive interior bins have matching negative-frequency components.
    # Do not double DC (bin 0) or Nyquist (last bin = 4000 Hz).
    magnitudes[1:-1] *= 2
    return magnitudes


def frequency_to_bin(frequency: int) -> int:
    """Convert a frequency in hertz to its DFT-bin index, k = fN/Fs."""
    exact_bin = frequency * SAMPLES_PER_CHARACTER / SAMPLE_RATE
    bin_index = int(round(exact_bin))

    # Every frequency in the assignment should lie exactly on a 25 Hz bin.
    if not np.isclose(exact_bin, bin_index):
        raise ValueError(f"{frequency} Hz does not lie exactly on a DFT bin.")
    return bin_index


def magnitude_at(magnitudes: np.ndarray, frequency: int) -> float:
    """Return the measured magnitude at one permitted frequency."""
    return float(magnitudes[frequency_to_bin(frequency)])


def detect_frequency(
    magnitudes: np.ndarray,
    candidates: tuple[int, ...],
) -> tuple[int, float]:
    """Return the strongest candidate frequency and a decision confidence ratio."""
    candidate_magnitudes = {
        frequency: magnitude_at(magnitudes, frequency)
        for frequency in candidates
    }
    ordered = sorted(
        candidate_magnitudes.items(), key=lambda item: item[1], reverse=True
    )

    detected_frequency, strongest = ordered[0]
    second_strongest = ordered[1][1]
    confidence = strongest / (second_strongest + np.finfo(float).eps)
    return detected_frequency, confidence


def decode_frame(frame: np.ndarray) -> tuple[str, dict[str, int | float | str]]:
    """Decode one 320-sample frame and return its character and measurements."""
    magnitudes = calculate_spectrum(frame)

    case_frequency, case_confidence = detect_frequency(magnitudes, CASE_FREQS)
    low_frequency, low_confidence = detect_frequency(magnitudes, LOW_FREQS)
    middle_frequency, middle_confidence = detect_frequency(
        magnitudes, MIDDLE_FREQS
    )
    high_frequency, high_confidence = detect_frequency(magnitudes, HIGH_FREQS)

    frequency_key = (low_frequency, middle_frequency, high_frequency)
    base_character = DECODER_MAP.get(frequency_key, "?")

    # A space is identified only by its three main frequencies; case is ignored.
    if base_character == " ":
        decoded_character = " "
    elif base_character == "?":
        decoded_character = "?"
    elif case_frequency == 200:
        decoded_character = base_character.upper()
    else:
        decoded_character = base_character.lower()

    details: dict[str, int | float | str] = {
        "character": decoded_character,
        "case_frequency": case_frequency,
        "low_frequency": low_frequency,
        "middle_frequency": middle_frequency,
        "high_frequency": high_frequency,
        "case_confidence": case_confidence,
        "low_confidence": low_confidence,
        "middle_confidence": middle_confidence,
        "high_confidence": high_confidence,
    }
    return decoded_character, details


def decode_with_fft(
    audio_samples: np.ndarray,
) -> tuple[str, list[dict[str, int | float | str]]]:
    """Split audio into 40 ms frames and decode every complete frame."""
    audio_samples = np.asarray(audio_samples, dtype=np.float64)
    if audio_samples.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono signal.")
    if audio_samples.size == 0:
        raise ValueError("The WAV file contains no audio samples.")
    if not np.all(np.isfinite(audio_samples)):
        raise ValueError("The audio contains NaN or infinite values.")

    complete_frames, trailing_samples = divmod(
        audio_samples.size, SAMPLES_PER_CHARACTER
    )
    if trailing_samples:
        raise ValueError(
            f"The WAV contains {trailing_samples} trailing samples; its length "
            f"must be a multiple of {SAMPLES_PER_CHARACTER}."
        )

    decoded_characters: list[str] = []
    all_details: list[dict[str, int | float | str]] = []

    for frame_index in range(complete_frames):
        start = frame_index * SAMPLES_PER_CHARACTER
        frame = audio_samples[start : start + SAMPLES_PER_CHARACTER]
        character, details = decode_frame(frame)
        decoded_characters.append(character)
        all_details.append(details)

    return "".join(decoded_characters), all_details


def calculate_accuracy(expected: str, decoded: str) -> tuple[int, int, float]:
    """Return correct positions, expected length, and character accuracy percent."""
    if not expected:
        raise ValueError("The expected string cannot be empty.")

    correct = sum(
        expected_character == decoded_character
        for expected_character, decoded_character in zip(expected, decoded)
    )
    total = len(expected)
    accuracy = 100.0 * correct / total
    return correct, total, accuracy


def print_details(details: list[dict[str, int | float | str]]) -> None:
    """Print the detected frequencies and confidence for each character."""
    print("\nPer-character FFT decisions:")
    for index, item in enumerate(details, start=1):
        character = item["character"]
        label = "SPACE" if character == " " else repr(character)
        print(
            f"{index:>3}. {label:<7} "
            f"case={item['case_frequency']:>4} Hz  "
            f"low={item['low_frequency']:>4} Hz  "
            f"middle={item['middle_frequency']:>4} Hz  "
            f"high={item['high_frequency']:>4} Hz  "
            f"confidence=({item['case_confidence']:.2f}, "
            f"{item['low_confidence']:.2f}, "
            f"{item['middle_confidence']:.2f}, "
            f"{item['high_confidence']:.2f})"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode the DSP project WAV using a 320-point FFT."
    )
    parser.add_argument(
        "filename",
        nargs="?",
        help="WAV file to decode; the program asks if this is omitted.",
    )
    parser.add_argument(
        "--expected",
        help="Original text, if known, for calculating character accuracy.",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="Show detected frequencies and confidence for every character.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    filename = args.filename
    if filename is None:
        filename = input("Enter the WAV filename: ").strip()

    if not filename:
        print("Error: A WAV filename is required.")
        return 1

    try:
        wav_path = resolve_wav_path(filename)
        audio_samples = read_wav_file(wav_path)
        decoded_text, details = decode_with_fft(audio_samples)

        print("\n--- Part Two: FFT Decoder Result ---")
        print(f"File: {wav_path}")
        print(f"Frames: {len(details)}")
        print(f"Decoded string: {decoded_text!r}")

        if args.expected is not None:
            correct, total, accuracy = calculate_accuracy(
                args.expected, decoded_text
            )
            print(f"Expected string: {args.expected!r}")
            print(f"Correct characters: {correct}/{total}")
            print(f"Accuracy: {accuracy:.2f}%")
            if len(decoded_text) != len(args.expected):
                print(
                    "Warning: decoded and expected strings have different lengths."
                )

        if args.details:
            print_details(details)

    except (OSError, ValueError, wave.Error) as error:
        print(f"Error: {error}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
