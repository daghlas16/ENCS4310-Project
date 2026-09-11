"""Inspect each encoded character with a NumPy FFT and Matplotlib graphs.

The encoder passes samples read back from its saved WAV to these functions.
Graphs explain the encoder; they do not implement the Part Two decoder.
"""

from pathlib import Path
import wave

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

from frequency_table import SAMPLE_RATE, SAMPLES_PER_CHARACTER, get_frequencies


def _check_text(text: str) :
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text:
        raise ValueError("At least one character is needed for a plot.")
    for character in text:
        get_frequencies(character)


def _check_samples(signal: np.ndarray, count: int) :
    if np.iscomplexobj(signal):
        raise ValueError("Audio samples must be real numbers.")
    samples = np.asarray(signal, dtype=np.float64)
    if samples.ndim != 1 or samples.size != count:
        raise ValueError(f"Expected a mono signal containing exactly {count} samples.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Audio samples must be finite.")
    return samples


def read_encoded_wav(filename: str | Path, text: str) -> np.ndarray:
    """Read this encoder's mono, 8000 Hz, PCM16 WAV as normalized samples."""
    _check_text(text)
    # encoder.py writes with this same standard-library module.
    with wave.open(str(filename), "rb") as wav_file:
        if wav_file.getframerate() != SAMPLE_RATE:
            raise ValueError("The plot expects a WAV sample rate of 8000 Hz.")
        if wav_file.getnchannels() != 1:
            raise ValueError("The plot expects a mono, single-channel WAV.")
        if wav_file.getsampwidth() != 2:
            raise ValueError("The plot expects a signed 16-bit PCM WAV.")
        frames = wav_file.readframes(wav_file.getnframes())

    # The encoder multiplied by 32767 before saving; undo that conversion.
    pcm = np.frombuffer(frames, dtype="<i2")
    samples = pcm.astype(np.float64) / 32767
    return _check_samples(samples, len(text) * SAMPLES_PER_CHARACTER)


def character_spectrum(segment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return frequency bins (Hz) and one-sided peak amplitudes for one frame."""
    segment = _check_samples(segment, SAMPLES_PER_CHARACTER)
    sample_count = len(segment)

    # Transform actual samples; do not construct the graph from the lookup table.
    amplitudes = np.abs(np.fft.rfft(segment)) / sample_count
    frequencies = np.fft.rfftfreq(sample_count, d=1 / SAMPLE_RATE)

    # Interior positive frequencies each have a negative-frequency partner.
    # DC and Nyquist (4000 Hz) do not: NEVER double these two endpoints.
    amplitudes[1:-1] *= 2
    return frequencies, amplitudes


def _make_figure(with_controls: bool):
    figure, axes = plt.subplots(2, 1, figsize=(10.8, 7.2), facecolor="white")
    figure.subplots_adjust(
        left=0.10, right=0.965, top=0.79,
        bottom=0.20 if with_controls else 0.13, hspace=0.75,
    )
    try:
        figure.canvas.manager.set_window_title("Encoder: character frequencies")
    except AttributeError:
        pass  # An image-only backend does not need a window title.
    heading = figure.suptitle("", fontsize=17, fontweight="bold", y=0.97)
    details = figure.text(0.10, 0.885, "", fontsize=10.5)
    figure.text(
        0.10, 0.035,
        "320 samples per character  |  Sample rate: 8000 Hz  |  FFT bin spacing: 25 Hz",
        fontsize=9, color="#536171",
    )
    return figure, axes, heading, details


def _draw_character(axes, heading, details, text, signal, index):
    character = text[index]
    start = index * SAMPLES_PER_CHARACTER
    segment = signal[start:start + SAMPLES_PER_CHARACTER]
    frequencies, amplitudes = character_spectrum(segment)
    expected = get_frequencies(character)
    label = "SPACE" if character == " " else repr(character)
    case_label = "space; case ignored" if character == " " else (
        "uppercase" if character.isupper() else "lowercase"
    )
    heading.set_text(f"Character {index + 1} of {len(text)}: {label} ({case_label})")
    details.set_text(
        f"Expected tones: {expected[0]} Hz (case), {expected[1]} Hz (low), "
        f"{expected[2]} Hz (middle), {expected[3]} Hz (high)\n"
        f"Position in full audio: {index * 40} to {(index + 1) * 40} ms"
    )

    waveform_axes, spectrum_axes = axes
    waveform_axes.clear()
    spectrum_axes.clear()
    time_ms = np.arange(SAMPLES_PER_CHARACTER) / SAMPLE_RATE * 1000
    waveform_axes.plot(time_ms, segment, color="#2468a0", linewidth=1.1)
    waveform_axes.set(
        title="Waveform: the four tones added together",
        xlabel="Time within this character (ms)", ylabel="Amplitude",
        xlim=(0, 40), ylim=(-1.0, 1.0),
    )

    # The full FFT curve comes from the measured waveform, including any small
    # rounding noise in the saved PCM file. Labels identify expected tone bins.
    spectrum_axes.plot(frequencies, amplitudes, color="#2468a0", linewidth=1.1)
    colors = ("#147d64", "#2468a0", "#aa5d13", "#8253a0")
    for frequency, color in zip(expected, colors):
        frequency_bin = int(round(frequency / (SAMPLE_RATE / SAMPLES_PER_CHARACTER)))
        amplitude = amplitudes[frequency_bin]
        spectrum_axes.plot([frequency], [amplitude], "o", color=color, markersize=5)
        spectrum_axes.annotate(
            f"{frequency} Hz", xy=(frequency, amplitude), xytext=(0, 10),
            textcoords="offset points", ha="center", fontsize=10, color=color,
        )
    spectrum_axes.set(
        title="FFT spectrum: which frequencies are in this character?",
        xlabel="Frequency (Hz)", ylabel="Tone amplitude",
        xlim=(-75, 4150), ylim=(0, max(0.28, float(amplitudes.max()) * 1.4)),
    )
    spectrum_axes.set_xticks(np.arange(0, 4001, 500))
    for axis in axes:
        axis.grid(True, alpha=0.20)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)


def create_character_viewer(text: str, signal: np.ndarray):
    """Return (figure, slider) for exploring the string; single letters need no slider."""
    _check_text(text)
    signal = _check_samples(signal, len(text) * SAMPLES_PER_CHARACTER)
    figure, axes, heading, details = _make_figure(with_controls=True)

    def draw(index):
        _draw_character(axes, heading, details, text, signal, int(index))
        figure.canvas.draw_idle()

    draw(0)
    slider = None
    if len(text) > 1:
        slider_axes = figure.add_axes([0.33, 0.105, 0.39, 0.025])
        slider = Slider(
            slider_axes, "Character", 0, len(text) - 1,
            valinit=0, valstep=1, color="#2468a0",
        )
        slider.valtext.set_visible(False)  # Position is shown as 1..N in the title.
        slider.on_changed(draw)
        previous = Button(figure.add_axes([0.10, 0.087, 0.12, 0.052]), "Previous")
        following = Button(figure.add_axes([0.80, 0.087, 0.12, 0.052]), "Next")

        def move(step):
            slider.set_val(max(0, min(len(text) - 1, int(slider.val) + step)))

        previous.on_clicked(lambda event: move(-1))
        following.on_clicked(lambda event: move(1))

        def on_key(event):
            if event.key in ("left", "right"):
                move(-1 if event.key == "left" else 1)

        figure.canvas.mpl_connect("key_press_event", on_key)
        # Matplotlib widgets must remain alive while their window is open.
        figure._encoder_widgets = (slider, previous, following)
    else:
        figure.text(0.10, 0.105, "One character: its waveform and spectrum are shown above.")
    return figure, slider


def show_character_plots(text: str, signal: np.ndarray):
    """Open one interactive window; use Previous/Next to inspect every occurrence."""
    create_character_viewer(text, signal)
    plt.show()


def export_character_plots(text: str, signal: np.ndarray, output_dir: str | Path):
    """Save one PNG per character occurrence, including repeated letters and spaces."""
    _check_text(text)
    signal = _check_samples(signal, len(text) * SAMPLES_PER_CHARACTER)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, character in enumerate(text):
        figure, axes, heading, details = _make_figure(with_controls=False)
        try:
            _draw_character(axes, heading, details, text, signal, index)
            # Letter names also differ on case-insensitive Windows filesystems.
            label = "space" if character == " " else (
                f"{character}_{'upper' if character.isupper() else 'lower'}"
            )
            path = output_dir / f"{index + 1:04d}_{label}.png"
            figure.savefig(path, dpi=150)
            paths.append(path)
        finally:
            plt.close(figure)
    return paths
