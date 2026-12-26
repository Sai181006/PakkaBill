"""Official call adapter; CPU import is safe and production loading awaits gate evidence."""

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

def load_patram(config):
    """Finish only after a successful Kaggle gate_report.json identifies the working load.

    The official invocation is now known and implemented above. The production
    loader still must use the option/revision/environment actually validated by
    the user on Kaggle. It must never download weights on the local PC.
    """
    raise NotImplementedError("Run 01_model_gate.ipynb on Kaggle and return gate_report.json before completing the production loader.")
