"""
Text refinement utilities.

Useful functions:
    - refine.
"""

from transformers.pipelines import pipeline
from transformers.pipelines.base import Pipeline


DEFAULT_BEAMS: int = 4
DEFAULT_BATCH_SIZE: int = 20


def refine(sentences: list[str],
           model: str,
           *,
           num_beams: int = DEFAULT_BEAMS,
           batch_size: int = DEFAULT_BATCH_SIZE
           ) -> list[str]:
    """
    Improve the sentences using the specified model.

    Args:
        sentences: List of sentences to improve.
        model: Model to use for refinement.
        num_beams: Number of beams for beam search.
        batch_size: Batch size for refinement.
    """

    # Get the refiner pipeline
    refiner: Pipeline = get_refiner_pipeline(model)

    # Refine the sentences
    refined_outputs: list[dict[str, str]] = refiner(sentences,  # type: ignore
                                                    do_sample = False,
                                                    num_beams = num_beams,
                                                    batch_size = batch_size
                                                    )
    refined_sentences: list[str] = [out['generated_text'] for out in refined_outputs]

    print(f"Refined {len(refined_sentences)} sentences using {model}.")
    return refined_sentences


def get_refiner_pipeline(model: str) -> Pipeline:
    """
    Get the refiner pipeline for the specified model.
    """

    # Return the pipeline
    return pipeline('text2text-generation', model = model)
