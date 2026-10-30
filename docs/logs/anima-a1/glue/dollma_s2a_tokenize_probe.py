# S2a: diffusers_anima tokenize_with_weights と OV tokenizer IR の突合 + 空 prompt 小 golden (記録のみ)
import os, sys, json
import numpy as np
REPO = r"E:\Develop\Projects\dollama"
OUT = r"E:\Develop\dollama-runs\anima-a1\glue"
sys.path.insert(0, os.path.join(REPO, "scripts"))
import openvino as ov, openvino_tokenizers
print("python", sys.version.split()[0], sys.executable)
print("openvino", ov.__version__, "openvino_tokenizers", openvino_tokenizers.__version__)
import torch
import dollma_probe_anima as P
import dollma_dump_anima_golden as D
from diffusers_anima.pipelines.anima import text_encoding as TE
INPUTS = ["(masterpiece:1.2)", "a (b) c", "\(x\)", "", "a  b\nc"]
core = ov.Core()
cq = core.compile_model(core.read_model(os.path.join(REPO, r"models\anima-tokenizers\qwen\openvino_tokenizer.xml")), "CPU")
ct = core.compile_model(core.read_model(os.path.join(REPO, r"models\anima-tokenizers\t5\openvino_tokenizer.xml")), "CPU")
pipe = P.load_anima_pipe(P.MODEL_SPECS[D.MODEL_KEY]["ckpt"], device="cuda", dtype="float32")
tok, te = pipe.prompt_tokenizer, pipe.text_encoder
te.eval()
for s in INPUTS:
    print("=" * 70); print("input:", repr(s))
    tk = tok.tokenize_with_weights(s)
    qi = [t for t, _ in tk["qwen3_06b"][0]]; qw = sorted(set(w for _, w in tk["qwen3_06b"][0]))
    ti = [t for t, _ in tk["t5xxl"][0]]; tw = sorted(set(w for _, w in tk["t5xxl"][0]))
    print("PY qwen ids", qi, "weights(set)", qw)
    print("PY t5   ids", ti, "weights(set)", tw)
    oq = cq([s]); ot = ct([s])
    print("OV qwen keys", list(oq.keys()) if hasattr(oq, "keys") else "?")
    ids = oq["input_ids"]; m = oq["attention_mask"]
    n = int(m.sum())
    print("OV qwen input_ids shape", ids.shape, "mask shape", m.shape, "dtype", ids.dtype, "n(mask sum)", n)
    print("OV qwen ids[:n]", ids[0][:n].tolist(), "tail-all-pad", bool((ids[0][n:] == 151643).all()))
    print("OV t5 keys", [k for k in ot.keys()] if hasattr(ot, "keys") else "?")
    tid = ot["input_ids"]
    print("OV t5 input_ids shape", tid.shape, "dtype", tid.dtype, "ids", tid[0].tolist(), "mask", ot["attention_mask"][0].tolist())
    q_ok = (n > 0 and ids[0][:n].tolist() == qi) if s else "n/a (empty: Py=[pad], OV n=%d)" % n
    ov_t = tid[0].tolist(); ov_t = ov_t if (ov_t and ov_t[-1] == 1) else ov_t + [1]
    t_ok = ov_t == ti
    print("MATCH qwen:", q_ok, " t5 (OV+eos vs PY):", t_ok)
# 空 prompt の小 golden
print("=" * 70); print("prepare_condition_inputs('') on CUDA FP32")
with torch.no_grad():
    h, t5_ids, t5_w = TE.prepare_condition_inputs(tok, te, [""], execution_device="cuda", model_dtype=torch.float32)
print("hidden shape", tuple(h.shape), "dtype", h.dtype, "t5_ids", t5_ids.tolist(), "t5_w", t5_w.flatten().tolist())
hf = h.float().cpu().numpy()
print("hidden stats: absmax %.4f mean %.6f std %.6f finite %s" % (np.abs(hf).max(), hf.mean(), hf.std(), np.isfinite(hf).all()))
print("hidden[0,0,:8]", hf[0, 0, :8].tolist())
np.save(os.path.join(OUT, "empty_te_hidden_f32.npy"), hf)
json.dump({"qwen_ids": [151643], "t5_ids": t5_ids.tolist()}, open(os.path.join(OUT, "empty_ids.json"), "w"))
print("saved npy/json")
