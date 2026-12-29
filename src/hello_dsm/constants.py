"""Special tokens reserved outside the character and braille-cell alphabets."""
BOS = "<BOS>"
EOS = "<EOS>"
PAD = "<PAD>"
UNK = "<UNK>"
EPAD = "<EPAD>"  # reserved, unused by default

SPECIAL_INPUT = [BOS, EOS, PAD, UNK]
SPECIAL_OUTPUT = [PAD, EOS, EPAD]
