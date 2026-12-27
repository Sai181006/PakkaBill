"""Official call adapter and the gate-verified production loader; CPU import is safe."""

def detect_runtime():
    """Allow hosted Kaggle/Colab only; never infer Colab from a local package alone."""
    from pathlib import Path
    import importlib.util
    import os
    import sys
    # Kaggle's image is built on Colab's, so Colab markers can exist there too.
    # Only a running Kaggle notebook sets this variable.
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and Path("/kaggle").is_dir():
        return "kaggle"
    # A Kaggle-named folder can be left behind by code running inside Colab.
    # Host-specific Colab markers take priority over that directory's existence.
    if Path("/content").is_dir():
        hosted = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_BACKEND_VERSION")
                      or "google.colab" in sys.modules)
        if not hosted:
            try:
                hosted = importlib.util.find_spec("google.colab") is not None
            except (ModuleNotFoundError, ValueError):
                hosted = False
        if hosted:
            return "colab"
    if Path("/kaggle").is_dir():
        return "kaggle"
    raise RuntimeError("Run model calls only on Kaggle or hosted Colab; never download weights on the PC.")

def cloud_paths(runtime):
    """Return output/cache paths without creating anything on the local PC."""
    from pathlib import Path
    if runtime == "kaggle":
        return Path("/kaggle/working"), Path("/kaggle/temp/pakkabill_hf")
    if runtime == "colab":
        return Path("/content/pakkabill_gate"), Path("/content/.cache/pakkabill_hf")
    raise ValueError("Unsupported cloud runtime")

def load_hf_token(runtime):
    """Read an existing environment token or the host's secret; never return/print it."""
    import os
    if os.environ.get("HF_TOKEN"):
        return
    if runtime == "kaggle":
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    elif runtime == "colab":
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    else:
        raise ValueError("Unsupported secret provider")
    if not isinstance(token, str) or not token.strip():
        raise ValueError("HF_TOKEN is missing or empty in the cloud secret store")
    os.environ["HF_TOKEN"] = token


def generate_official(model, processor, torch, image, prompt, max_new_tokens=768, request_scores=False):
    """Single-image adaptation of ask() in the supplied official hf_examples.py.

    torch is injected, so CPU tests can verify the contract without installing it.
    The score branch is an explicit experiment with standard Transformers flags,
    not a claim that Patram supports them. Field confidence remains None until
    token-to-field alignment is implemented and verified.
    """
    images = [image]
    media = [{"type": "image"} for _ in images]
    turns = [(prompt, None)]
    messages = []
    for i, (question, answer) in enumerate(turns):
        content = (media if i == 0 else []) + [{"type": "text", "text": question}]
        messages.append({"role": "user", "content": content})
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    kwargs = {"images": list(images)} if images else {}
    inputs = processor(text=text, return_tensors="pt", **kwargs).to(model.device)
    with torch.inference_mode():
        if request_scores:
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 return_dict_in_generate=True, output_scores=True)
            sequences = out.sequences
        else:
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            sequences = out
    generated = sequences[:, inputs["input_ids"].shape[1]:]
    answer = processor.post_process_image_text_to_text(generated)[0].strip()
    result = {"raw_text": answer, "new_tokens": int(generated.shape[1]), "token_conf": None}
    if request_scores:
        scores = getattr(out, "scores", None)
        result["scores_returned"] = scores is not None and len(scores) > 0
        if result["scores_returned"]:
            token_ids = generated[0].tolist()
            if len(scores) != len(token_ids):
                raise ValueError("Score-step count differs from generated-token count")
            import math
            token_scores = []
            for token_id, step in zip(token_ids, scores):
                log_probability = float(torch.log_softmax(step[0].float(), dim=-1)[token_id].item())
                if not math.isfinite(log_probability):
                    raise ValueError("Generated-token score is not finite")
                token_scores.append({"token_id": int(token_id), "log_probability": log_probability})
            result["generated_token_scores"] = token_scores
        else:
            result["generated_token_scores"] = None
        result["field_confidence_status"] = "not measured: field alignment not implemented"
    return result

class ScoreRecorder:
    """Pass calls through to Patram, asking for scores, so generate_official stays exactly as supplied."""
    def __init__(self, model):
        self.model, self.device = model, model.device

    def generate(self, **kwargs):
        self.prompt_length = kwargs['input_ids'].shape[1]
        self.output = self.model.generate(**kwargs, return_dict_in_generate=True, output_scores=True)
        return self.output.sequences


def token_table(recorder, tokenizer, torch, raw_text):
    """Rows for confidence.py: text position, probability, and what Patram nearly wrote instead."""
    ids = recorder.output.sequences[0, recorder.prompt_length:].tolist()
    if len(recorder.output.scores) != len(ids):
        raise ValueError('Score-step count differs from generated-token count')
    logs = torch.log_softmax(torch.stack([step[0] for step in recorder.output.scores]).float(), dim=-1)
    best, choice = logs.topk(2, dim=-1)
    best, choice = best.tolist(), choice.tolist()
    chosen = logs[torch.arange(len(ids)), torch.tensor(ids)].tolist()
    decode = lambda part: tokenizer.decode(part, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    full = decode(ids)
    lead = len(full) - len(full.lstrip())
    rows = []
    for i, token in enumerate(ids):
        other = 1 if choice[i][0] == token else 0
        rows.append([max(0, len(decode(ids[:i + 1])) - lead), round(chosen[i], 5),
                     decode([choice[i][other]]), round(max(best[i][other], -99.0), 5)])
    # A mismatch is saved, not fatal: the rows can still be aligned later from this text.
    return rows, None if full.strip() == raw_text else 'decoded text differs: ' + full


class PatramReader:
    """Callable reader used by run_reads. Also returns token probabilities for field confidence."""
    synthetic = False

    def __init__(self, model, processor, torch, settings, metadata):
        self.model, self.processor, self.torch = model, processor, torch
        self.model_id = settings['id']
        self.revision = settings['revision']
        self.quantisation = settings['quantisation']
        self.max_new_tokens = settings['max_new_tokens']
        self.metadata = metadata

    def __call__(self, image, prompt):
        recorder = ScoreRecorder(self.model)
        result = generate_official(recorder, self.processor, self.torch, image, prompt,
                                   max_new_tokens=self.max_new_tokens)
        result.update(tokens=None, token_error=None)
        try:
            result['tokens'], result['token_error'] = token_table(recorder, self.processor.tokenizer, self.torch, result['raw_text'])
        except Exception as exc:  # keep the reading; the missing scores are recorded and counted
            result['token_error'] = f'{type(exc).__name__}: {exc}'
        return result

    def release_memory(self):
        self.torch.cuda.empty_cache()


def load_patram(config):
    """Load the setup measured by the passing Colab gate: option C on one hosted GPU.

    Other options are refused because no gate has measured them. Vision layers stay
    out of 4-bit: Patram casts pixels to patch_embedding.weight.dtype, and a 4-bit
    weight is uint8, which would erase the image without raising an error.
    """
    import os
    import re
    settings = config.get('model') or {}
    if settings.get('option') != 'C' or settings.get('quantisation') != 'bitsandbytes-4bit':
        raise ValueError('Only gate-verified option C (bitsandbytes-4bit) can be loaded')
    if settings.get('id') != 'bharatgenai/Patram1.5-7B':
        raise ValueError('Model ID differs from the gate')
    if not re.fullmatch(r'[a-f0-9]{40}', str(settings.get('revision'))):
        raise ValueError('An exact model revision is required')
    runtime = detect_runtime()  # refuses the local PC before anything is imported or downloaded
    load_hf_token(runtime)
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU is available. Select a GPU runtime and reconnect.')
    shared = {'revision': settings['revision'], 'trust_remote_code': True, 'token': os.environ['HF_TOKEN']}
    processor = AutoProcessor.from_pretrained(settings['id'], **shared)
    model = AutoModelForImageTextToText.from_pretrained(
        settings['id'], torch_dtype=torch.float16, device_map={'': 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=['vision_tower', 'adapter', 'lm_head']), **shared).eval()
    image_layers = [m.weight for n, m in model.named_modules() if n.endswith('patch_embedding')]
    if not image_layers or not all(w.is_floating_point() for w in image_layers):
        raise RuntimeError('Patram image layer is not floating point; images would be erased')
    metadata = {'runtime': runtime, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                'transformers': transformers.__version__, 'dtype': 'float16'}
    return PatramReader(model, processor, torch, settings, metadata)
