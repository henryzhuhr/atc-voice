"""Make the two local pause controls from the single approved 0a67 source.

Use only after rechecking that the contributor's file is still available
under the terms described in README.md. No download or redistribution.
"""
import argparse
from array import array
from hashlib import sha256
from pathlib import Path
import sys
import wave


SOURCE_SHA256 = "4bd75d0ef0ad3f4e82ac075eab2a132651d2463f83bec210edeeccaf69294886"
RATE = 24000
# Milliseconds relative to the full-length excerpt, excluding long quiet gaps.
WINDOWS = [(100, 1040), (1780, 2760), (3140, 4300)]


def shorten(samples):
    overlap = RATE // 100
    out = array("h")
    for start, stop in WINDOWS:
        segment = samples[start * RATE // 1000 : stop * RATE // 1000]
        if not out:
            out.extend(segment)
            continue
        for i in range(overlap):
            a, b = out[i - overlap], segment[i]
            out[i - overlap] = round((a * (overlap - 1 - i) + b * i) / (overlap - 1))
        out.extend(segment[overlap:])
    return out


def prepare(source, destination, short=False):
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("This control only applies to the documented source and revision")
    if sys.byteorder != "little":
        raise RuntimeError("Requires little-endian PCM")
    with wave.open(str(source)) as src:
        if (src.getframerate(), src.getsampwidth(), src.getnchannels()) != (RATE, 2, 1):
            raise ValueError("Expected 24 kHz mono PCM16")
        src.setpos(72720)
        pcm = array("h", src.readframes(189360 - 72720))
    if short:
        pcm = shorten(pcm)
    with destination.open("xb") as stream, wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    print(destination.name, len(pcm) / RATE, sha256(destination.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--short", action="store_true", help="Reduce pauses and blend the quiet joins")
    args = parser.parse_args()
    prepare(args.source, args.output, args.short)
