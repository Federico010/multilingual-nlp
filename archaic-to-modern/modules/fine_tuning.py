"""
Module to fine-tune models.

Useful functions:
    - fine_tune_seq2seq
    - fine_tune_causal_lm
    - get_finetuned_model
"""

from pathlib import Path

from bert_score import score as bert_score
from datasets import Dataset
import numpy as np
from numpy.typing import NDArray
import peft
from rouge_score.rouge_scorer import RougeScorer
from rouge_score.scoring import Score as RougeScore
import sacrebleu
import torch
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer import Trainer
from transformers.trainer_callback import EarlyStoppingCallback
from transformers.trainer_seq2seq import Seq2SeqTrainer
from transformers.trainer_utils import EvalPrediction, get_last_checkpoint
from transformers.training_args_seq2seq import Seq2SeqTrainingArguments
from transformers.training_args import TrainingArguments

from modules import paths


def compute_metrics(eval_preds: EvalPrediction, tokenizer: PreTrainedTokenizerBase, seq2seq: bool) -> dict[str, float]:
    """
    Compute BLEU, ROUGE-L, and BERT  scores.
    """

    # Decode predictions and labels
    preds: NDArray[np.int_]|NDArray[np.float32]
    labels: NDArray[np.int_]
    preds, labels = eval_preds  # type: ignore

    # Convert ignored labels to padding token ID
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)   # type: ignore

    if not seq2seq:
        preds = np.argmax(preds, axis = -1) # from logits to predicted token IDs
        # In a causal LM the logits at position t predict token t + 1: align them with the labels
        preds, labels = preds[:, :-1], labels[:, 1:]
        preds = np.where(labels != tokenizer.pad_token_id, preds, tokenizer.pad_token_id)   # score only the answer
    decoded_preds: list[str] = [pred.strip() for pred in tokenizer.batch_decode(preds, skip_special_tokens = True)]
    decoded_labels: list[str] = [label.strip() for label in tokenizer.batch_decode(labels, skip_special_tokens = True)]

    # Compute scores
    bleu: float = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels]).score
    rouge_scorer: RougeScorer = RougeScorer(['rougeL'], use_stemmer = True)
    rouge_scores: dict[str, RougeScore] = rouge_scorer.score('\n'.join(decoded_labels), '\n'.join(decoded_preds))
    rouge: float = rouge_scores['rougeL'].fmeasure
    bert_f1: torch.Tensor = bert_score(decoded_preds, decoded_labels, model_type = 'bert-base-multilingual-cased')[2]

    return {
        'bleu': bleu,
        'rougeL': rouge,
        'bert_f1': bert_f1.mean().item()
    }


def causal_lm_examples(tokenizer: PreTrainedTokenizerBase, prompts: list[str], answers: list[str], max_length: int = 384) -> Dataset:
    """
    Build training examples for a causal language model: the answer follows the prompt in the same sequence,
    and only the answer tokens are scored (the prompt positions get the label -100).

    Args:
        tokenizer: tokenizer of the model.
        prompts: chat prompts, already formatted with the chat template.
        answers: expected answers, one per prompt.
        max_length: length of every example; prompt and answer must fit, otherwise an error is raised.
    """

    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []
    pad: int = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id    # type: ignore

    for prompt, answer in zip(prompts, answers, strict = True):
        prompt_ids: list[int] = tokenizer(prompt, add_special_tokens = False)['input_ids']    # type: ignore
        answer_ids: list[int] = tokenizer(answer, add_special_tokens = False)['input_ids'] + [tokenizer.eos_token_id]    # type: ignore
        ids: list[int] = prompt_ids + answer_ids
        if len(ids) > max_length:
            raise ValueError(f"Example of {len(ids)} tokens does not fit in max_length = {max_length}")

        n_pad: int = max_length - len(ids)
        input_ids.append(ids + [pad] * n_pad)
        attention_mask.append([1] * len(ids) + [0] * n_pad)
        labels.append([-100] * len(prompt_ids) + answer_ids + [-100] * n_pad)

    return Dataset.from_dict({'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels})


def fine_tune_seq2seq(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, train_set: Dataset, val_set: Dataset, model_name: str = 'finetuned') -> None:
    """
    Fine-tune a sequence-to-sequence model using LoRA.
    """

    # LoRA configuration
    lora_config: peft.LoraConfig = peft.LoraConfig(task_type = peft.TaskType.SEQ_2_SEQ_LM,
                                                   r = 8,
                                                   target_modules = ['q_proj', 'v_proj'],
                                                   use_rslora = True
                                                   )
    peft_model: peft.PeftModel = peft.get_peft_model(model, lora_config)    # type: ignore

    # Training parameters
    args: Seq2SeqTrainingArguments = Seq2SeqTrainingArguments(num_train_epochs = 1000,  # unlimited epochs
                                                              auto_find_batch_size = True,
                                                              metric_for_best_model = 'eval_loss',
                                                              eval_strategy = 'epoch',
                                                              save_strategy = 'epoch',
                                                              bf16 = True,
                                                              label_names = ['labels'],
                                                              save_total_limit = 1,
                                                              load_best_model_at_end = True,
                                                              predict_with_generate = True,
                                                              output_dir = str(paths.MODEL_DIR / model_name),
                                                              logging_dir = str(paths.LOG_DIR / model_name),
                                                              report_to = 'tensorboard'
                                                              )

    trainer: Seq2SeqTrainer = Seq2SeqTrainer(callbacks = [EarlyStoppingCallback(early_stopping_patience = 3)],
                                             model = peft_model,
                                             args = args,
                                             train_dataset = train_set,
                                             eval_dataset = val_set,    # type: ignore
                                             processing_class = tokenizer,
                                             compute_metrics = lambda eval_preds: compute_metrics(eval_preds, tokenizer, seq2seq = True)
                                             )

    # Start training
    trainer.train()


def fine_tune_causal_lm(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, train_set: Dataset, val_set: Dataset, model_name: str = 'finetuned') -> None:
    """
    Fine-tune a causal language model using LoRA.
    """

    # LoRA configuration
    lora_config: peft.LoraConfig = peft.LoraConfig(task_type = peft.TaskType.CAUSAL_LM, r = 8, use_rslora = True)
    peft_model: peft.PeftModel = peft.get_peft_model(model, lora_config)    # type: ignore

    # Training parameters
    args: TrainingArguments = TrainingArguments(num_train_epochs = 1000,    # unlimited epochs
                                                auto_find_batch_size = True,
                                                metric_for_best_model = 'eval_loss',
                                                eval_strategy = 'epoch',
                                                save_strategy = 'epoch',
                                                bf16 = True,
                                                label_names = ['labels'],
                                                save_total_limit = 1,
                                                load_best_model_at_end = True,
                                                output_dir = str(paths.MODEL_DIR / model_name),
                                                logging_dir = str(paths.LOG_DIR / model_name),
                                                report_to = 'tensorboard'
                                                )

    trainer: Trainer = Trainer(callbacks = [EarlyStoppingCallback(early_stopping_patience = 3)],
                               model = peft_model,
                               args = args,
                               train_dataset = train_set,
                               eval_dataset = val_set,
                               processing_class = tokenizer,
                               compute_metrics = lambda eval_preds: compute_metrics(eval_preds, tokenizer, seq2seq = False)
                               )
    
    # Start training
    trainer.train()


def get_finetuned_model(model_name: str, lang: str = '') -> str:
    """
    Get the fine-tuned version of the specified model.
    """

    model_name = f'{model_name}_finetuned'
    if lang:
        model_name = f'{model_name}-{lang}'
    
    model_path: Path = paths.MODEL_DIR / model_name
    return get_last_checkpoint(model_path)  # type: ignore
