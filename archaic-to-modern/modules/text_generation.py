"""
Text generation utilities.

Useful functions:
    - generate.
    - get_quantized_model.
    - chat_prompts.
"""

from collections.abc import Iterable

import torch
from transformers.modeling_utils import PreTrainedModel
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.auto.modeling_auto import AutoModelForCausalLM
from transformers.pipelines import pipeline
from transformers.pipelines.base import Pipeline
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.utils.quantization_config import BitsAndBytesConfig


DEFAULT_BEAMS: int = 4
DEFAULT_BATCH_SIZE: int = 10


def generate(prompts: list[str],
             model: str,
             *,
             max_new_tokens: int = 1024,
             num_beams: int = DEFAULT_BEAMS,
             batch_size: int = DEFAULT_BATCH_SIZE,
             quantized_model: bool = False
             ) -> list[str]:
    """
    Generate text using the specified model and prompt.
    """

    # Get the text generation pipeline
    text_generator: Pipeline = get_generation_pipeline(model, quantized_model)

    # Generate the text
    generated_outputs: list[list[dict[str, str]]] = text_generator(prompts, # type: ignore
                                                                   max_new_tokens = max_new_tokens,
                                                                   num_beams = num_beams,
                                                                   batch_size = batch_size,
                                                                   return_full_text = False
                                                                   )
    generated_sentences: list[str] = [out[0]['generated_text'] for out in generated_outputs]

    print(f"Generated {len(generated_sentences)} sentences using {model}.")
    return generated_sentences


def get_generation_pipeline(model: str, quantized: bool = False) -> Pipeline:
    """
    Get the text generation pipeline for the specified model.
    """

    model_to_load: str|PreTrainedModel
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model, padding_side = 'left')

    if quantized:
        model_to_load = get_quantized_model(model)
    else:
        model_to_load = model

    text_gen_pipeline: Pipeline = pipeline('text-generation', model = model_to_load, tokenizer = tokenizer)   # type: ignore

    return text_gen_pipeline


def get_quantized_model(model: str) -> PreTrainedModel:
    """
    Get a quantized version of the specified model.
    """

    quant_config: BitsAndBytesConfig = BitsAndBytesConfig(load_in_4bit = True,
                                                          bnb_4bit_compute_dtype = torch.bfloat16,
                                                          bnb_4bit_use_double_quant = True,
                                                          bnb_4bit_quant_type = 'nf4'
                                                          )
    return AutoModelForCausalLM.from_pretrained(model, quantization_config = quant_config, torch_dtype = torch.bfloat16)


def chat_prompts(instruction: str,
                 target_sentences: list[str],
                 tokenizer: PreTrainedTokenizerBase,
                 examples: Iterable[tuple[str, str]] = tuple(),
                 enable_thinking: bool = False
                 ) -> list[str]:
    """
    Build prompts in chat format, adding examples if provided.

    Args:
        instruction: The instruction to include in the prompt.
        target_sentences: The sentences to generate prompts for.
        tokenizer: The tokenizer to use for formatting.
        examples: Optional examples to include in the prompts.
        enable_thinking: Whether to enable thinking in the prompts.
    """

    # ChatML format
    chatml_prompts: list[list[dict[str, str]]] = []
    for sentence in target_sentences:

        chat: list[dict[str, str]] = [{'role': 'system', 'content': instruction}]
        for ex_prompt, ex_answer in examples:
            chat.append({'role': 'user', 'content': ex_prompt})
            chat.append({'role': 'assistant', 'content': ex_answer})
        chat.append({'role': 'user', 'content': sentence})

        chatml_prompts.append(chat)

    # Convert to strings
    prompts: list[str] = []
    for conversation in chatml_prompts:
        chat_conversation: str = tokenizer.apply_chat_template(conversation,    # type: ignore
                                                               tokenize = False,
                                                               add_generation_prompt = True,
                                                               enable_thinking = enable_thinking
                                                               )
        prompts.append(chat_conversation)

    return prompts
