"""Compare exact-length, original bucketed and masked Kokoro encoders on one CPU thread.

Run .local/coreai/.venv/bin/python tools/coreai/kokoro_padding.py from the repo root.
Use --output to save per-token predictions, including both boundary tokens.
"""
import argparse
import json
from pathlib import Path

import torch

from export_kokoro import COREAI_DIR, ENCODER_BUCKETS, MODEL_DIR, KokoroEncoderCoreAI, load_kokoro_weights


def encode(encoder, tokens, style, size):
    valid = len(tokens) + 2
    ids = torch.zeros((1, size), dtype=torch.int32)
    ids[0, 1:valid - 1] = torch.tensor(tokens, dtype=torch.int32)
    mask = torch.zeros((1, size))
    mask[:, :valid] = 1
    d, t_en, pred_dur = encoder(ids, mask, style)
    result = {"d": d[0], "t_en": t_en[0].T, "pred_dur": pred_dur[0]}
    for name, value in result.items():
        if not value.isfinite().all() or value[valid:].count_nonzero():
            raise ValueError(f"Non-finite or unmasked output in {name}")
    return {k: v[:valid] for k, v in result.items()}


def summarize(outputs, exact, speed):
    # Swift Float.rounded() rounds positive half-ties upward. MLX.round uses
    # nearest-even and clips to 100; report its recorded count separately.
    def durations(raw):
        return torch.tensor([max(1, int(v + 0.5)) for v in (raw / speed).tolist()])

    pred = outputs["pred_dur"]
    rounded = durations(pred)
    return {
        "frames": rounded.sum().item(),
        "changed_tokens": (rounded != durations(exact["pred_dur"])).sum().item(),
        "max_abs": {k: (v - exact[k]).abs().max().item() for k, v in outputs.items()},
        "pred_dur": pred.tolist(),
        "durations": rounded.tolist(),
    }


@torch.no_grad()
def compare(encoder, metrics, vocab, styles, speed):
    # Keep only the exact outputs until the second pass. The identical encoder
    # and parameters are reused, with the LSTMs split once between passes.
    cases = []
    for item in metrics:
        tokens = [vocab[ch] for ch in item["phonetics"]["phonemes"]]
        count = len(tokens)
        if count != item["tokenCount"] or count >= len(styles) or count + 2 > max(ENCODER_BUCKETS):
            raise ValueError(f"Invalid token count or missing voice row for {item['sampleID']}")
        style = styles[count:count + 1]
        bucket = next(size for size in ENCODER_BUCKETS if size >= count + 2)
        exact = encode(encoder, tokens, style, count + 2)
        original = encode(encoder, tokens, style, bucket)
        row = {
            "sampleID": item["sampleID"], "tokenCount": count, "bucket": bucket,
            "voice": item["voice"], "speed": speed, "mlx_frames": item["frameCount"],
            "exact": summarize(exact, exact, speed),
            "original": summarize(original, exact, speed),
        }
        cases.append((row, tokens, style, exact))

    encoder.mask_padding()
    for row, tokens, style, exact in cases:
        masked = encode(encoder, tokens, style, row["bucket"])
        row["masked"] = summarize(masked, exact, speed)
        yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--assets", type=Path, default=COREAI_DIR)
    ap.add_argument("--run", type=Path, default=Path("results/three-models/bench/kml-test"))
    ap.add_argument("--output", type=Path, help="Optional JSON with predictions and errors for all three encoder outputs")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths = sorted((args.run / "chunks").glob("*-r0-a1.metrics.json"))
    if not paths:
        ap.error(f"No measured Kokoro metrics in {args.run / 'chunks'}")
    metrics = [json.loads(path.read_text()) for path in paths]
    meta = json.loads((args.run / "config-screen-r0-a1.json").read_text())["backendMetadata"]
    voice, speed = meta["voice"], float(meta["speed"])
    if not voice.replace("_", "").isalnum() or any(m["voice"] != voice for m in metrics):
        ap.error("Expected a single Kokoro voice matching the run metadata")
    cfg = json.loads((args.model_dir / "config.json").read_text())
    vocab = json.loads((args.assets / "kokoro_vocab.json").read_text())
    if cfg["vocab"] != vocab:
        ap.error("Kokoro checkpoint and Core AI vocabularies differ")
    voice_bytes = (args.assets / "kokoro_voices" / f"{voice}.bin").read_bytes()
    styles = torch.frombuffer(bytearray(voice_bytes), dtype=torch.float32).reshape(-1, 256)
    encoder = KokoroEncoderCoreAI(cfg).eval()
    load_kokoro_weights(encoder, None, args.model_dir / "kokoro-v1_0.safetensors")
    print("ID  valid/bucket  MLX  exact  original  masked   changed tokens   max |pred_dur - exact| (original / masked)")
    rows = list(compare(encoder, metrics, vocab, styles, speed))
    for row in rows:
        old, new = row["original"], row["masked"]
        print(f"{row['sampleID']:>2}  {row['tokenCount']+2:>5}/{row['bucket']:<6} "
              f"{row['mlx_frames']:>3}  {row['exact']['frames']:>5}  {old['frames']:>8}  {new['frames']:>6}"
              f"   {old['changed_tokens']:>6} / {new['changed_tokens']:<6}"
              f"   {old['max_abs']['pred_dur']:.6g} / {new['max_abs']['pred_dur']:.6g}")
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    if any(row["masked"]["changed_tokens"] for row in rows):
        raise SystemExit("Masked per-token durations differ from exact-length PyTorch")


if __name__ == "__main__":
    main()
