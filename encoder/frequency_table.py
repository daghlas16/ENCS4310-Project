
from string import ascii_letters

SAMPLE_RATE = 8000                  # Samples per second (Hz).
CHARACTER_DURATION = 0.040          # Seconds per character (40 ms).
SAMPLES_PER_CHARACTER = 320        # 8000 * 0.040.
TONE_AMPLITUDE = 0.2               # Four tones have a maximum sum of 0.8.

LOWERCASE_FREQUENCY = 100
UPPERCASE_FREQUENCY = 200

# Letter: (low component, middle component, high component), in Hz.
# These are the table's column names; the values are not always sorted.
LETTER_FREQUENCIES = {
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

SPACE_FREQUENCIES = (1000, 2000, 4000)
# space's case as "don't care". convention is 100 Hz
# so that space also has four tones. Decoders must ignore its case tone.
SPACE_CASE_FREQUENCY = 100


def get_frequencies(character: str) -> tuple[int, int, int, int]:
    """Return (case, low, middle, high) for one ASCII letter or literal space."""
    if not isinstance(character, str):
        raise TypeError("Character must be a string.")
    if len(character) != 1:
        raise ValueError("Pass exactly one character.")

    if character == " ":
        return (SPACE_CASE_FREQUENCY, *SPACE_FREQUENCIES)

    if character not in ascii_letters:
        raise ValueError(
            f"Unsupported character {character!r}. Use only A-Z, a-z, and spaces."
        )

    # Use an uppercase key for lookup, but preserve the original case.
    low, middle, high = LETTER_FREQUENCIES[character.upper()]
    case = UPPERCASE_FREQUENCY if character.isupper() else LOWERCASE_FREQUENCY
    return (case, low, middle, high)
