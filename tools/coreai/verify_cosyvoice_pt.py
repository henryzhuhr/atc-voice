#!/usr/bin/env python3
"""Verify CosyVoice 2 & 3 PyTorch end-to-end synthesis using precomputed ref voice packs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from hyperpyyaml import load_hyperpyyaml

import logging, types
_mu = types.ModuleType("matcha.utils")
_mu.__path__ = [str(Path(".local/coreai/CosyVoice/third_party/Matcha-TTS/matcha/utils").resolve())]
_mpy = types.ModuleType("matcha.utils.pylogger")
_mpy.get_pylogger = lambda name=__name__: logging.getLogger(name)
_mu.pylogger = _mpy
sys.modules.update({"matcha.utils": _mu, "matcha.utils.pylogger": _mpy})

sys.path.insert(0, str(Path(".local/coreai/CosyVoice").resolve()))
sys.path.insert(0, str(Path(".local/coreai/CosyVoice/third_party/Matcha-TTS").resolve()))
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
Qwen2ForCausalLM.from_pretrained = classmethod(lambda cls, p, **kw: cls(Qwen2Config.from_pretrained(p)))


def run_version(ver: int, out_dir: Path):
    if ver == 2:
        mdir = Path(".local/demo-models/cosyvoice2-0.5b")
        rdir = Path(".local/coreai/cosyvoice2_refs")
        yaml_path = mdir / "cosyvoice2.yaml"
        llm_pt = mdir / "llm.pt"
    else:
        mdir = Path(".local/demo-models/cosyvoice3-0.5b")
        rdir = Path(".local/coreai/cosyvoice3_refs")
        yaml_path = mdir / "cosyvoice3.yaml"
        llm_pt = mdir / "llm.rl.pt"

    import io
    yaml_text = yaml_path.read_text()
    if "# gan related module" in yaml_text:
        yaml_text = yaml_text.split("# gan related module")[0]
    configs = load_hyperpyyaml(io.StringIO(yaml_text), overrides={"qwen_pretrain_path": str(mdir / "CosyVoice-BlankEN")})

    llm = configs["llm"].eval()
    flow = configs["flow"].eval()
    hift = configs["hift"].eval()

    llm.load_state_dict(torch.load(llm_pt, map_location="cpu", weights_only=True), strict=True)
    flow.load_state_dict(torch.load(mdir / "flow.pt", map_location="cpu", weights_only=True), strict=True)
    hift_sd = {k: v for k, v in torch.load(mdir / "hift.pt", map_location="cpu", weights_only=True).items() if "disc" not in k}
    hift.load_state_dict(hift_sd, strict=True)

    tok = AutoTokenizer.from_pretrained(str(mdir / "CosyVoice-BlankEN"))

    cases = [
        ("zh", "zh_male", "国航幺两三四，跑道洞九左，可以起飞。"),
        ("en", "en_male", "Air China one two three four, runway zero niner left, cleared for takeoff."),
    ]
    for cid, ref_id, text in cases:
        meta = json.loads((rdir / f"{ref_id}.json").read_text())
        spk = torch.from_numpy(np.fromfile(rdir / f"{ref_id}.spk.bin", dtype="<f4")).unsqueeze(0)
        p_tok = torch.from_numpy(np.fromfile(rdir / f"{ref_id}.tok.bin", dtype="<i4")).long().unsqueeze(0)
        p_mel = torch.from_numpy(np.fromfile(rdir / f"{ref_id}.mel.bin", dtype="<f4")).reshape(1, meta["mel_len"], 80)

        if ver == 3 and "<|endofprompt|>" in meta["prompt_text"]:
            prefix, rest = meta["prompt_text"].split("<|endofprompt|>", 1)
            p_txt_ids = torch.tensor([tok.encode(prefix) + [151646] + tok.encode(rest)], dtype=torch.long)
        else:
            p_txt_ids = torch.tensor([tok.encode(meta["prompt_text"])], dtype=torch.long)
        t_ids = torch.tensor([tok.encode(text)], dtype=torch.long)

        with torch.inference_mode():
            gen_toks = list(llm.inference(
                text=t_ids,
                text_len=torch.tensor([t_ids.shape[1]], dtype=torch.int32),
                prompt_text=p_txt_ids,
                prompt_text_len=torch.tensor([p_txt_ids.shape[1]], dtype=torch.int32),
                prompt_speech_token=p_tok,
                prompt_speech_token_len=torch.tensor([p_tok.shape[1]], dtype=torch.int32),
                embedding=spk,
            ))
            gen_t = torch.tensor([gen_toks], dtype=torch.long)
            mel, _ = flow.inference(
                token=gen_t,
                token_len=torch.tensor([gen_t.shape[1]], dtype=torch.int32),
                prompt_token=p_tok,
                prompt_token_len=torch.tensor([p_tok.shape[1]], dtype=torch.int32),
                prompt_feat=p_mel,
                prompt_feat_len=torch.tensor([p_mel.shape[1]], dtype=torch.int32),
                embedding=spk,
                streaming=False,
                finalize=True,
            )
            wav, _ = hift.inference(speech_feat=mel)
            wav_np = wav.squeeze().cpu().numpy()
        out_wav = out_dir / f"cosyvoice{ver}_pt_{cid}.wav"
        sf.write(str(out_wav), wav_np, 24000)
        print(f"[OK] v{ver} [{cid}]: tokens={len(gen_toks)} dur={len(wav_np)/24000:.2f}s -> {out_wav}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/Users/henryzhuhr/.gemini/antigravity/brain/351a3eff-fd88-434f-9ea4-265e32c52683/scratch")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_version(2, out_dir)
    run_version(3, out_dir)


if __name__ == "__main__":
    main()
