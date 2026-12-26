"""The sole production model boundary. No model package is imported on the CPU."""
def load_patram(config):
    """BLOCKED: complete only from hf_examples.py and returned gate_report.json.

    Return a PakkaBill callable(image, prompt) producing raw_text, new_tokens,
    token_conf (None unless field-aligned scores were verified). This is our adapter
    contract, not a statement about Patram's API. It must expose model_id,
    revision (exact commit), quantisation, synthetic=False and GPU/version metadata.
    Use seed 42 and do_sample=False. Never load weights outside Kaggle.
    """
    raise NotImplementedError('Official hf_examples.py and a successful gate_report.json are required; no Patram calls were guessed.')
