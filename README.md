# String Encoder

Part One of the ENCS4310 project. Encodes English letters and spaces into a WAV file, plays the audio, and can display each character's waveform and FFT spectrum.

## Run

Open a terminal inside the `encoder` folder. Use Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
python encoder.py
```

On Windows, if `python` reports a missing module, use `py` instead - some systems have more than one Python installed and `py` selects the right one.

Enter your text when prompted. The program saves `encoded.wav` in the current folder. Running it again replaces that file.

To also open the waveform and FFT viewer, with Previous / Next buttons:

```bash
python encoder.py --plot
```

To save the character plots as PNG images without audio playback:

```bash
python encoder.py --text "Hello World" --no-play --save-plots plots
```

The images are saved in the folder you name, here `plots`.

## Test it

```bash
python -m unittest -v test_encoder test_encoder_plots
```

27 tests. They check all 52 letters and space against an independently typed copy of the assignment table.

## Files

- `encoder.py`: text input, audio generation, saving, and playback.
- `frequency_table.py`: shared character frequencies and settings.
- `encoder_plots.py`: character waveforms and FFT plots.
- `test_encoder.py`, `test_encoder_plots.py`: automated tests.
- `requirements.txt`: required Python libraries (NumPy and Matplotlib).

## For the Decoder Team

| Property | Value |
| --- | --- |
| Audio format | Mono, signed 16-bit PCM WAV |
| Sample rate | 8000 Hz |
| Character length | 40 ms = 320 samples |
| Tones per character | 4, each at amplitude 0.2 |
| Letter case | 100 Hz for lowercase; 200 Hz for uppercase |
| Separators between characters | None |
| Character mapping | See `frequency_table.py` |

Split the WAV's audio samples into consecutive blocks of 320, starting with the first sample. Spaces also occupy a full block. Read the samples from the WAV file itself rather than regenerating them.

Import the table instead of retyping it:

```python
from frequency_table import get_frequencies, SAMPLES_PER_CHARACTER
case, low, middle, high = get_frequencies("A")   # (200, 400, 800, 1600)
```

**Space:** Identify it from the `(1000, 2000, 4000) Hz` triple and ignore the case tone completely. This encoder adds 100 Hz for space, but the decoder must not require that choice in externally supplied files.

**4000 Hz:** This is the Nyquist frequency (`Fs / 2`). For the filter bank, use a suitable high-pass filter for this channel, with its cutoff below 4000 Hz. A conventional band-pass cannot extend above Nyquist. See the [SciPy filter-design reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html).

For FFT decoding, include the 4000 Hz bin. If scaling to one-sided amplitudes, do not double the DC or Nyquist bins.

**Why the FFT is convenient here:** 40 ms gives a bin spacing of 8000 / 320 = 25 Hz, and every frequency in the table is an exact multiple of 25. Each tone completes a whole number of cycles per block, so there is no spectral leakage and no window function is needed. Read four single bins instead of searching for peaks.

The decoder will need SciPy for `scipy.signal` filters; the encoder does not.

# FFT Decoder

Part Two of the ENCS4310 project. The FFT decoder reads the encoded WAV file, divides it into 40 ms frames, detects the four frequencies in each frame, and converts them back into English letters and spaces.

## Run

Open a terminal in the main project folder, then run:

```bash
python decoder/fft_decoder.py
```

On Windows, you can use:

```powershell
py .\decoder\fft_decoder.py
```

Enter the path of the WAV file when prompted. For example:

```text
encoder/encoded.wav
```

The program displays the detected character in every frame and prints the complete decoded string.

## Evaluate Accuracy

To encode a new string, decode it, and calculate the accuracy automatically, run:

```bash
python evaluate_FFT.py
```

On Windows:

```powershell
py .\evaluate_FFT.py
```

Enter a string containing uppercase letters, lowercase letters, and spaces. The program creates `evaluation.wav`, decodes it, and displays the number and percentage of correctly decoded characters.

## Files

* `decoder/fft_decoder.py`: performs the FFT analysis and decodes the WAV file.
* `evaluate_FFT.py`: generates a test signal and calculates the decoder accuracy.

