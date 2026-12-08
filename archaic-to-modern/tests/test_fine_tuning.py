"""Training examples and metrics of the causal LM fine-tuning (Minerva)."""

import numpy as np
import pytest
import torch
from transformers.trainer_utils import EvalPrediction

from modules import fine_tuning


class CharTokenizer:
    """One token per character: enough to check where the prompt ends and the answer begins."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {'input_ids': [ord(c) for c in text]}

    def batch_decode(self, batch, skip_special_tokens: bool = True) -> list[str]:
        return [''.join(chr(t) for t in seq if t > 1) for seq in batch]


def test_answer_follows_prompt_and_only_answer_is_scored() -> None:
    ds = fine_tuning.causal_lm_examples(CharTokenizer(), ['<prompt> archaic?'], ['modern'], max_length = 40)
    ids, labels, mask = ds[0]['input_ids'], ds[0]['labels'], ds[0]['attention_mask']
    n_prompt, n_answer = len('<prompt> archaic?'), len('modern') + 1    # + eos
    assert len(ids) == len(labels) == len(mask) == 40
    assert ''.join(chr(t) for t in ids[:n_prompt]) == '<prompt> archaic?'    # the sentence is in the input
    assert labels[:n_prompt] == [-100] * n_prompt
    assert labels[n_prompt:n_prompt + n_answer] == ids[n_prompt:n_prompt + n_answer]
    assert labels[n_prompt + n_answer - 1] == CharTokenizer.eos_token_id
    assert labels[n_prompt + n_answer:] == [-100] * (40 - n_prompt - n_answer)
    assert sum(mask) == n_prompt + n_answer


def test_too_long_example_is_an_error_not_a_silent_truncation() -> None:
    with pytest.raises(ValueError):
        fine_tuning.causal_lm_examples(CharTokenizer(), ['x' * 60], ['modern'], max_length = 64)


def test_causal_metrics_compare_each_logit_with_the_next_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fine_tuning, 'bert_score', lambda preds, refs, **kw: (None, None, torch.ones(len(preds))))
    tok = CharTokenizer()
    ds = fine_tuning.causal_lm_examples(tok, ['translate: '], ['oggi piove molto forte sulla città'], max_length = 48)
    ids, labels = np.array([ds[0]['input_ids']]), np.array([ds[0]['labels']])
    # (BLEU needs at least four words) A perfect model: the logits at position t put all the mass on token t + 1
    logits = np.full((1, 48, 256), -1e4, dtype = np.float32)
    logits[0, np.arange(47), ids[0, 1:]] = 0
    scores = fine_tuning.compute_metrics(EvalPrediction(predictions = logits, label_ids = labels), tok, seq2seq = False)    # type: ignore
    assert scores['bleu'] == pytest.approx(100)
