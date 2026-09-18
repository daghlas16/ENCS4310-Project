"""Encode one test string, decode it with the  FFT decoder, and calculate accuracy.

Place this file in the DSP-Project root, beside encoder/ and decoder/.
The entered string is encoded immediately before decoding, so the accuracy is
always calculated using the correct original text.
"""

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
ENCODER_DIR = PROJECT_DIR / "encoder"

# Allow Python to find the project modules and the encoder frequency table.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(ENCODER_DIR) not in sys.path:
    sys.path.append(str(ENCODER_DIR))

from encoder.encoder import encode_text, save_wav
from decoder import FFT_decoder


CLEAN_WAV = PROJECT_DIR / "evaluation_clean.wav"


def print_result(original, decoded):
    """Print the original text, decoded text, and character accuracy."""
    correct, accuracy = FFT_decoder.calculate_accuracy(original, decoded)

    print("\n---FFT decoder ---")
    print("Original string:", repr(original))
    print("Decoded string: ", repr(decoded))
    print(f"Correct characters: {correct}/{len(original)}")
    print(f"Accuracy: {accuracy:.2f}%")


def main():
    original_text = input("Enter the string to test: ")

    if original_text == "":
        print("Error: Enter at least one English letter or space.")
        return

    try:
        # Encode the exact string entered by the user and save it as a WAV file.
        clean_signal = encode_text(original_text)
        save_wav(clean_signal, CLEAN_WAV)

        # Decode the newly created clean WAV file using the FFT decoder.
        decoded_text = FFT_decoder.decode_wav(CLEAN_WAV)

        # Compare the decoded text with the original entered string.
        print_result(original_text, decoded_text)
        print(f"Clean WAV: {CLEAN_WAV.name}")

    except (OSError, ValueError) as error:
        print("Error:", error)


if __name__ == "__main__":
    main()
