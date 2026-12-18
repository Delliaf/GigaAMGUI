#!/usr/bin/env python3
"""Export the unchanged official GigaAM v4 E2E weights for the experimental Android build."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument("snapshot", type=Path)
p.add_argument("destination", type=Path)
p.add_argument("--example", type=Path, help="Public speech WAV for CPU reference validation")
args = p.parse_args()
source = args.snapshot.resolve()
out = args.destination.resolve()
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(source))

import numpy as np
import onnx
import sentencepiece
import torch
from modeling_gigaam import GigaAMConfig, GigaAMModel, DualASRExport, _export_advance, onnx_converter

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cfg = GigaAMConfig.from_pretrained(source, local_files_only=True)
cfg._tokenizer_paths = {name: str(source / name) for name in ("e2e_tokenizer.model", "raw_tokenizer.model")}
# Use the standard Hugging Face loader, not the convenience wrapper that also
# downloads an independent long-form VAD; the app already provides Silero VAD.
from transformers import PreTrainedModel
wrapper = PreTrainedModel.from_pretrained.__func__(GigaAMModel, source, config=cfg, local_files_only=True)
model = wrapper.model.float().eval()
model.heads = torch.nn.ModuleDict({"e2e": model.heads["e2e"]})
model.encoder._onnx_context = None
model.encoder.export_language_dim = 0
rng = torch.Generator().manual_seed(613)
features = torch.randn((1, 64, 128), generator=rng)
length = torch.tensor([128], dtype=torch.long)
example = (features, length)
graph = DualASRExport(model)
with model.encoder.onnx_export_mode() if hasattr(model.encoder, "onnx_export_mode") else __import__("contextlib").nullcontext():
    if not (out / "hexagon_v4_encoder.onnx").is_file(): onnx_converter("hexagon_v4_encoder", graph, str(out), example, model.encoder.input_names(), graph.output_names, graph.dynamic_axes(), export_dtype=None)
    if not (out / "hexagon_v4_advance.onnx").is_file(): _export_advance(model, out, "hexagon_v4_advance", features)

tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(source / "e2e_tokenizer.model"))
(out / "hexagon_v4_vocab.txt").write_text("".join(
    f"{tokenizer.id_to_piece(i)} {i}\n" for i in range(tokenizer.get_piece_size())
), encoding="utf-8")
for name in ("hexagon_v4_encoder", "hexagon_v4_advance"):
    file = out / (name + ".onnx")
    proto = onnx.load(file, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in proto.graph.initializer):
        proto = onnx.load(file)
        onnx.save_model(proto, file, save_as_external_data=False)
    onnx.checker.check_model(str(file))
    del proto

if args.example:
    import onnxruntime as ort
    import soundfile as sf
    import torchaudio.functional as AF
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    advance = ort.InferenceSession(str(out / "hexagon_v4_advance.onnx"), opts, providers=["CPUExecutionProvider"])
    wav, rate = sf.read(args.example, dtype="float32", always_2d=True)
    audio = torch.from_numpy(wav.mean(axis=1)).reshape(1, -1)
    if rate != 16000: audio = AF.resample(audio, rate, 16000)
    with torch.inference_mode():
        feat, sizes = model.preprocessor(audio, torch.tensor([audio.shape[-1]], dtype=torch.long))
        f = feat.numpy()
        n = sizes.numpy().astype(np.int64)
        ref_len, ref_projected = graph(feat, sizes)
    names = {"audio_signal": f, "length": n}
    expected = advance.run(None, {"projected": ref_projected.numpy(), "lengths": ref_len.numpy().astype(np.int64)})[0]
    enc = ort.InferenceSession(str(out / "hexagon_v4_encoder.onnx"), opts, providers=["CPUExecutionProvider"])
    count, projected = enc.run(None, names)
    actual = advance.run(None, {"projected": projected, "lengths": count.astype(np.int64)})[0]
    ref_tokens = expected[expected >= 0]
    tokens = actual[actual >= 0]
    assert tokens.size > 0, "Empty reference transcript"
    np.testing.assert_array_equal(ref_tokens, tokens)
    del enc
    qopt = ort.SessionOptions()
    qopt.intra_op_num_threads = 2
    qopt.add_free_dimension_override_by_name("batch_size", 1)
    qopt.add_free_dimension_override_by_name("seq_len", 2240)
    enc = ort.InferenceSession(str(out / "hexagon_v4_encoder.onnx"), qopt, providers=["CPUExecutionProvider"])
    fixed = np.pad(f, ((0,0), (0,0), (0,2240-f.shape[-1])))
    fixed_count, fixed_projected = enc.run(None, {"audio_signal": fixed, "length": n})
    fixed_tokens = advance.run(None, {"projected": fixed_projected, "lengths": fixed_count.astype(np.int64)})[0]
    np.testing.assert_array_equal(count, fixed_count)
    np.testing.assert_array_equal(tokens, fixed_tokens[fixed_tokens>=0])
    print("FP32_REFERENCE_OK", "tokens=", tokens.size, "features=", f.shape, "fixed=", fixed.shape, flush=True)

manifest = {}
for name in ("hexagon_v4_encoder.onnx", "hexagon_v4_advance.onnx", "hexagon_v4_vocab.txt"):
    file = out / name
    with file.open("rb") as f:
        manifest[name] = {"size": file.stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}
(out / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2), flush=True)
