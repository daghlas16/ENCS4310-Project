"""Turn English letters and spaces into the assignment's multi-tone WAV file.

Run: py encoder.py

It asks for a string, saves encoded.wav in the working directory, plays it,
then shows the waveform and FFT spectrum of each character.

Optional switches:
    --text "Hello World"   use this text instead of asking
    --output name.wav      save under a different file name
    --no-play              save without playing the sound
    --save-plots           write a PNG for each character instead of a window
"""

from pathlib import Path
import sys
import wave

import numpy as np

from frequency_table import (
    SAMPLE_RATE,
    SAMPLES_PER_CHARACTER,
    TONE_AMPLITUDE,
    get_frequencies,
)


def encode_character(character):
    # Look up the four frequencies for this character.
    frequencies = get_frequencies(character)

    # Sample times: 0/8000, 1/8000, ... 319/8000 seconds.
    # Do not include a sample at 0.040 seconds: it belongs to the next frame.
    time = np.arange(SAMPLES_PER_CHARACTER) / SAMPLE_RATE

    # Start with silence, then add one tone at a time.
    segment = np.zeros(SAMPLES_PER_CHARACTER)

    for frequency in frequencies:
        # Cosine is needed at 4000 Hz. A sine starting at zero would vanish
        # there, because 4000 Hz is exactly half the sampling rate.
        tone = np.cos(2 * np.pi * frequency * time)
        segment = segment + TONE_AMPLITUDE * tone

    return segment


def encode_text(text):
    # Check that the input is a string.
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    # Check that the string is not empty.
    if text == "":
        raise ValueError("Enter at least one letter or space.")

    # Encode every character, keeping its case and every space.
    segments = []
    for character in text:
        segments.append(encode_character(character))

    # Join them with no gaps: every block of 320 samples is one character.
    return np.concatenate(segments)


def save_wav(signal, filename):
    # Make sure the samples are decimal numbers in a NumPy array.
    signal = np.asarray(signal, dtype=float)

    # Check that the audio contains one channel.
    if signal.ndim != 1:
        raise ValueError("Audio must be a one-dimensional array.")

    # Check that there are samples to save.
    if signal.size == 0:
        raise ValueError("Audio cannot be empty.")

    # Reject invalid numbers such as NaN or infinity.
    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio contains invalid numbers.")

    # Samples must fit within the allowed amplitude range.
    if np.max(np.abs(signal)) > 1:
        raise ValueError("Audio amplitudes must be between -1 and 1.")

    # Convert decimal samples into 16-bit integers for the WAV.
    # "<i2" means 2-byte integers, smallest byte first, as WAV files use.
    pcm = np.rint(signal * 32767).astype("<i2")

    # Create and write the WAV file.
    with wave.open(str(filename), "wb") as wav_file:
        wav_file.setnchannels(1)           # Mono: one channel.
        wav_file.setsampwidth(2)           # Two bytes: 16 bits.
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm.tobytes())


def play_wav(filename):
    # Windows has a built-in player, so nothing extra is needed.
    if sys.platform == "win32":
        import winsound

        winsound.PlaySound(
            str(Path(filename).resolve()),
            winsound.SND_FILENAME | winsound.SND_NODEFAULT,
        )
        return

    # Mac and Linux need the sounddevice package.
    try:
        import sounddevice
    except ImportError as error:
        raise RuntimeError(
            "Playback on this system needs sounddevice: "
            "py -m pip install sounddevice. "
            "You can also open the saved WAV in an audio player."
        ) from error

    # Read the samples back and turn them into decimal numbers again.
    with wave.open(str(filename), "rb") as wav_file:
        frames = wav_file.readframes(wav_file.getnframes())
        sample_rate = wav_file.getframerate()

    samples = np.frombuffer(frames, dtype="<i2") / 32767
    sounddevice.play(samples, samplerate=sample_rate)
    sounddevice.wait()


def get_option(name, default):
    # Return the word written after an option such as --text, or the default.
    options = sys.argv[1:]
    if name in options:
        position = options.index(name)
        if position + 1 < len(options):
            return options[position + 1]
    return default


def main():
    from encoder_plots import (
        read_encoded_wav,
        show_character_plots,
        export_character_plots,
    )

    # Read the optional switches from the command line.
    options = sys.argv[1:]
    wants_playback = "--no-play" not in options
    wants_png_files = "--save-plots" in options
    text = get_option("--text", None)
    filename = get_option("--output", "encoded.wav")

    try:
        # 1. Ask for text, unless --text already gave it.
        if text is None:
            text = input("Enter English letters and spaces: ")

        # 2. Generate the sound.
        signal = encode_text(text)

        # 3. Save the sound.
        save_wav(signal, filename)

        # 4. Display information.
        print(f"Saved: {filename}")
        print(f"Characters: {len(text)}")
        print(f"Duration: {len(signal) / SAMPLE_RATE:.3f} seconds")

        # 5. Play the saved sound, unless --no-play was given.
        if wants_playback:
            play_wav(filename)

        # 6. Read the saved samples back, then plot them.
        saved_signal = read_encoded_wav(filename, text)
        if wants_png_files:
            paths = export_character_plots(text, saved_signal, "plots")
            print(f"Saved {len(paths)} plots in the plots folder")
        else:
            show_character_plots(text, saved_signal)

    except (TypeError, ValueError, OSError, RuntimeError, wave.Error, EOFError) as error:
        print(f"Error: {error}")
        return 1

    return 0


if __name__ == "__main__":
    # Importing these functions in a decoder or test does not prompt or play.
    sys.exit(main())