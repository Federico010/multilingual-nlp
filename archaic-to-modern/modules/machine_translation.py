"""
Machine translation utilities.

Useful functions:
    - translate.
"""

from transformers.pipelines import pipeline
from transformers.pipelines.base import Pipeline


DEFAULT_BEAMS: int = 4
DEFAULT_BATCH_SIZE: int = 20


def translate(sentences: list[str],
              model: str,
              src_lang: str,
              tgt_lang: str,
              *,
              num_beams: int = DEFAULT_BEAMS,
              batch_size: int = DEFAULT_BATCH_SIZE
              ) -> list[str]:
    """
    Translate the input sentences using the specified model.

    Args:
        sentences: List of sentences to translate.
        model: Model to use for translation.
        src_lang: Source language code (e.g., 'it').
        tgt_lang: Target language code (e.g., 'en').
        num_beams: Number of beams for beam search.
        batch_size: Batch size for translation.
    """

    # Get the translation pipeline
    translator: Pipeline = get_translation_pipeline(model, src_lang, tgt_lang)
    # Translate the sentences
    translated_out: list[dict[str, str]] = translator(sentences,    # type: ignore
                                                      do_sample = False,
                                                      num_beams = num_beams,
                                                      batch_size = batch_size
                                                      )
    translated_sentences: list[str] = [out['translation_text'] for out in translated_out]

    print(f"Translated {len(translated_sentences)} sentences from {src_lang} to {tgt_lang} using {model}.")
    return translated_sentences


def get_translation_pipeline(model: str, src_lang: str, tgt_lang: str) -> Pipeline:
    """
    Get the translation pipeline for the specified model.
    """

    # Create the pipeline
    translation_pipeline: Pipeline
    if 'm2m100' in model:
        translation_pipeline = pipeline('translation',
                                        model = model,
                                        src_lang = src_lang,
                                        tgt_lang = tgt_lang,
                                        max_length = 1024
                                        )
    else:
        translation_pipeline = pipeline('translation', model = model)

    return translation_pipeline
