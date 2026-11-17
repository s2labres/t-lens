"""Word directions through the Jacobian lens, from a loaded Hugging Face model and the public lens files."""
import numpy as np

LENS_REPO = 'neuronpedia/jacobian-lens'


def single_token_id(tokenizer, word):
    """Token id of a word that is a single token (with or without a leading space), else None."""
    for s in (' ' + word, word):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
    return None


def jacobian_lens(lens_file, layer, repo=LENS_REPO):
    """Mean Jacobian of the lens at a decoder layer, as an array (hidden, hidden)."""
    import torch
    from huggingface_hub import hf_hub_download
    z = torch.load(hf_hub_download(repo, lens_file), map_location='cpu', weights_only=False, mmap=True)
    J = z['J'][layer] if 'J' in z else z['jacobian_sum'][layer] / (z.get('n_done') or z.get('n_prompts'))
    return J.float().numpy()


def unembedding_rows(model, token_ids):
    """Rows of the unembedding for the given tokens, scaled by the final normalization gain (1 + weight for Gemma)."""
    W = model.get_output_embeddings().weight
    gain = model.get_decoder().norm.weight.float()
    if 'gemma' in type(model).__name__.lower():
        gain = 1.0 + gain
    rows = W[list(token_ids)].float() * gain
    return rows.detach().cpu().numpy()


def word_directions(model, tokenizer, words, lens):
    """{word: unit Jacobian-lens direction} for the single-token words, and the list of words that are not one token."""
    from .directions import unit
    ids = {w: single_token_id(tokenizer, w) for w in words}
    found = [w for w in words if ids[w] is not None]
    vecs = unit(unembedding_rows(model, [ids[w] for w in found]) @ lens)
    return dict(zip(found, vecs)), [w for w in words if ids[w] is None]
