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
# FFT Decoder

Part Two of the ENCS4310 project. The FFT decoder reads an encoded WAV file and divides its samples into consecutive 40 ms frames. At a sampling frequency of 8000 Hz, each frame contains 320 samples and represents one character.

For every frame, the decoder calculates the FFT magnitude and checks the expected frequencies. It selects the strongest frequency from the case, low, middle, and high frequency groups. The three letter frequencies identify the character, while 100 Hz represents lowercase and 200 Hz represents uppercase. A space is identified by the `(1000, 2000, 4000) Hz` combination, and its case frequency is ignored.

## Run

Before running the decoder, run the encoder to create `encoded.wav`. When the encoder is executed from inside the `encoder` folder, the generated file is saved as `encoder/encoded.wav`.

The project should have the following structure:

```text
project-folder/
├── encoder/
│   └── encoded.wav
├── decoder/
│   └── fft_decoder.py
└── evaluate_FFT.py
```

Open a terminal in the main project folder and run:

```bash
python decoder/fft_decoder.py
```

On Windows, you can use:

```powershell
py .\decoder\fft_decoder.py
```

Enter the path of the encoded WAV file when prompted:

```text
Enter the WAV filename: encoder/encoded.wav
```

The decoder displays the character detected in every 40 ms frame and then prints the complete decoded string.

For example:

```text
Frame 1: 'H'
Frame 2: 'e'
Frame 3: 'l'
Frame 4: 'l'
Frame 5: 'o'
Frame 6: SPACE
Frame 7: 'W'
Frame 8: 'o'
Frame 9: 'r'
Frame 10: 'l'
Frame 11: 'd'

Decoded string: 'Hello World'
```

## Evaluate Accuracy

The `evaluate_FFT.py` file tests the complete encoding and decoding process. It asks the user to enter a string, encodes that exact string into a WAV file, decodes the generated signal using the FFT decoder, and compares the decoded text with the original input.

Run it from the main project folder:

```bash
python evaluate_FFT.py
```

On Windows:

```powershell
py .\evaluate_FFT.py
```

For example, enter:

```text
Enter the string to test: Hello World
```

The program displays:

```text
--- FFT decoder ---
Original string: 'Hello World'
Decoded string:  'Hello World'
Correct characters: 11/11
Accuracy: 100.00%
WAV file: evaluation.wav
```

The accuracy is calculated as:

```text
Accuracy = correctly decoded characters / original string length × 100
```

Uppercase letters, lowercase letters, and spaces are compared exactly. For example, decoding uppercase `A` as lowercase `a` is counted as an incorrect character.

The entered string may contain only:

* Uppercase English letters `A-Z`
* Lowercase English letters `a-z`
* Spaces

The generated `evaluation.wav` file is replaced every time the evaluation program is run.

## Files

* `decoder/fft_decoder.py`: reads the WAV file, performs the FFT analysis, and decodes every character.
* `evaluate_FFT.py`: generates a test signal, decodes it, and calculates the character accuracy.
* `encoder/encoded.wav`: the WAV file generated by the encoder and used as an input to the decoder.
* `evaluation.wav`: the WAV file generated by the accuracy evaluation.
* `encoder/frequency_table.py`: contains the frequency combinations and shared signal settings.

The decoder will need SciPy for `scipy.signal` filters; the encoder does not.

