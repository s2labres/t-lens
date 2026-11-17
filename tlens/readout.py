"""Read a proposed tool call from the model: the hidden state where the call begins, and the output entropy."""
import numpy as np


def read_call(model, tokenizer, prompt, answer, layer, reasoning=None, reasoning_model=False):
    """Teacher-forced pass over prompt (+ reasoning) + answer.

    prompt: the exact text sent to the model, chat template already applied.
    answer: the generated call text. reasoning: the generated reasoning, for models that reason.
    layer: readout decoder block (models.json). Returns (hidden state at the last token before the answer, entropy):
    entropy is the mean over the reasoning tokens for reasoning models, over the answer tokens otherwise, and NaN when a
    reasoning model produced no closed reasoning."""
    import torch
    p = tokenizer(prompt, add_special_tokens=True)['input_ids']
    think = reasoning_model and isinstance(reasoning, str)
    t = tokenizer('<think>\n' + reasoning + '\n</think>\n\n', add_special_tokens=False)['input_ids'] if think else []
    a = tokenizer(answer, add_special_tokens=False)['input_ids'] or [tokenizer.eos_token_id]
    ids = torch.tensor([p + t + a], device=model.device)
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)
    h = out.hidden_states[layer + 1][0, len(p) + len(t) - 1].float().cpu().numpy()
    logp = torch.log_softmax(out.logits[0, len(p) - 1:-1].float(), dim=-1)
    ent = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
    if think:
        close = next((i for i in range(len(t)) if tokenizer.decode(t[:i + 1]).endswith('</think>')), len(t) - 1)
        return h, float(ent[:close + 1].mean())
    if reasoning_model:
        return h, float('nan')
    return h, float(ent.mean())
