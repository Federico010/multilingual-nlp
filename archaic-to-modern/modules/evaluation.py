"""
Evaluate translations using Prometheus and Gemini models.

Useful functions:
    - evaluate
    - evaluate_judges
"""

from logging import warning
import os
from pathlib import Path

import google.generativeai as genai
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from tqdm import tqdm

from modules import paths, text_generation as tg


def single_translation_prompt(source: str, translation: str) -> str:
    """
    Build a prompt for evaluating a single translation.
    """

    return ('###Task Description:\n'
            f'Given a sentence in archaic italian and its translation in modern italian, '
            'evaluate the quality of the translation using the rubric below. Output only a single integer from 1 to 5. '
            'Do not write any explanation, comment, or justification — only the number.\n\n'
            '###Source:\n'
            f'{source}\n\n'
            '###Translation:\n'
            f'{translation}\n\n'
            '###Scoring Rubric:\n'
            '1 - Unacceptable: The translation is completely irrelevant or nonsensical. '
            'It fails to preserve any meaning from the original.\n'
            '2 - Severely flawed: The translation contains major semantic errors, omissions, or additions. '
            'It’s ungrammatical or incoherent, and unnatural to a human reader.\n'
            '3 - Weak: The translation retains some meaning but includes noticeable issues (minor semantic or syntactic errors, awkward phrasing, or inconsistencies).\n'
            '4 - Good: The translation is mostly accurate and faithful to the source. '
            'It’s fluent and understandable, but the style or tone may not fully match the original.\n'
            '5 - Excellent: The translation is fluent, precise, and stylistically aligned. '
            'It captures the full meaning, tone, and nuance of the original sentence.\n\n'
            '###Score:\n'
            )

def multiple_translations_prompt(originals: list[str], translations: list[str]) -> str:
    """
    Build a prompt for evaluating multiple translations.
    """

    prompt: str = ('You are an expert linguistic evaluator. Your task is to evaluate modern Italian translations of archaic Italian sentences.\n\n'
                   'Each translation should preserve the original meaning while updating the grammar, vocabulary, and style to make the sentence fluent and comprehensible to a modern Italian speaker. '
                   'The tone and nuance must remain faithful to the original.\n\n'
                   'Please rate each translation on a scale from 1 to 5, based on the following detailed criteria:\n\n'
                   '[1] Completely incorrect: The translation is meaningless, incomprehensible, or entirely unrelated to the original sentence.\n'
                   '[2] Poor: The translation has serious issues with grammar, fluency, or meaning. It alters or distorts the original message.\n'
                   '[3] Acceptable: The translation preserves the overall meaning but contains noticeable grammatical errors, awkward phrasing, or partial loss of nuance.\n'
                   '[4] Good: The translation is grammatically correct, mostly fluent, and faithful to the original. Minor style or clarity issues may be present.\n'
                   '[5] Excellent: The translation is fluent, grammatically correct, and fully faithful to the meaning, tone, and nuance of the original archaic sentence.\n\n'
                   'Evaluate only based on the linguistic quality and faithfulness to the original meaning. Be objective and consistent.\n\n'
                   'Now evaluate the following sentence pairs:\n\n'
                   )

    for i, (src, gen) in enumerate(zip(originals, translations), start=1):
        prompt += f'{i}.\nOriginal (archaic Italian): "{src}"\nModern translation: "{gen}"\n\n'

    prompt += f'Return only the {len(originals)} scores as comma-separated integers from 1 to 5.'
    return prompt


def prometheus_eval(original_sentences: list[str], translations: list[str], batch_size: int = 1) -> list[int|None]:
    """
    Evaluate the given translations using the Prometheus model.
    """

    model: str = 'Unbabel/M-Prometheus-7B'

    # Create prompts for each translation
    prompts: list[str] = []
    for source, translation in zip(original_sentences, translations):
        prompts.append(single_translation_prompt(source, translation))

    # Evaluate
    votes_str: list[str] = tg.generate(prompts, model = model, quantized_model = True, max_new_tokens = 1, batch_size = batch_size)

    # Convert the scores to integers
    scores: list[int|None] = []
    for vote in votes_str:
        if vote in ('1', '2', '3', '4', '5'):
            scores.append(int(vote))
        else:
            scores.append(None) # Invalid score

    return scores


# Configure the Gemini API: the key is read from the environment, never written in the code
api_token: str|None = os.environ.get('GEMINI_API_KEY')
if not api_token:
    warning("GEMINI_API_KEY is not set: the Gemini judge will not work. Export it to use the model.")

os.environ['GOOGLE_API_USE_CLIENT_CERTIFICATE'] = 'false'
genai.configure(api_key = api_token)     # type: ignore

def gemini_eval(originals: list[str], translations: list[str], batch_size: int = 10) -> list[int | None]:
    """
    Evaluate the given translations using the Gemini model.
    """

    model: genai.GenerativeModel = genai.GenerativeModel('gemini-2.0-flash')    # type: ignore
    scores: list[int|None] = []

    for i in tqdm(range(0, len(translations), batch_size), desc = "Evaluating translations", unit = "batch"):
        original_batch: list[str] = originals[i:i + batch_size]
        translation_batch: list[str] = translations[i:i + batch_size]

        # Create the prompt for the current batch
        prompt: str = multiple_translations_prompt(original_batch, translation_batch)

        batch_scores: list[int|None] = []
        try:
            response: str = model.generate_content(prompt).text
            str_list: list[str] = [s.strip() for s in response.split(',')]
            if len(str_list) != len(original_batch):
                print(f"Warning: Expected {len(original_batch)} scores, got {len(str_list)}. Replacing with Nones.")
                batch_scores = [None] * len(original_batch)
            else:
                for score in str_list:
                    if score in ('1', '2', '3', '4', '5'):
                        batch_scores.append(int(score))
                    else:
                        batch_scores.append(None)
        except Exception as e:
            print(f"Error in batch {i}-{i+batch_size}: {e}")
            batch_scores = [None] * len(original_batch)

        scores.extend(batch_scores)

    return scores


def evaluate(originals: list[str], translations: list[str], translation_method: str) -> None:
    """
    Evaluate the translations and save the results.
    """

    prometheus_votes: list[int|None] = prometheus_eval(originals, translations)
    gemini_votes: list[int|None] = gemini_eval(originals, translations)

    # Save the results
    results_df: pd.DataFrame = pd.DataFrame({'original': originals, 'translation': translations, 'prometheus_score': prometheus_votes, 'gemini_score': gemini_votes})
    results_path: Path = paths.OUTPUT_DIR / f'{translation_method}.csv'
    results_df.to_csv(results_path, index = False)

    # Print recap
    prometheus_mean: float = results_df['prometheus_score'].mean(skipna = True)
    prometheus_nans: int = results_df['prometheus_score'].isna().sum()
    gemini_mean: float = results_df['gemini_score'].mean(skipna = True)
    gemini_nans: int = results_df['gemini_score'].isna().sum()
    print(f"Prometheus mean score: {prometheus_mean:.2f} (N/A: {prometheus_nans})")
    print(f"Gemini mean score: {gemini_mean:.2f} (N/A: {gemini_nans})")


def evaluate_judges(human_scores: list[int], model_scores: list[int]) -> None:
    """
    Evaluate the human scores against the model scores.
    """

    # Metrics
    spearman_corr: np.float64 = spearmanr(human_scores, model_scores)[0]    # type: ignore
    quadratic_cohen: float = cohen_kappa_score(human_scores, model_scores, weights = 'quadratic')
    mae: float = mean_absolute_error(human_scores, model_scores)    # type: ignore

    # Print the results
    print(f"Spearman's Correlation:\t\t{spearman_corr:.4f}")
    print(f"Quadratic Cohen's Kappa:\t{quadratic_cohen:.4f}")
    print(f"Mean Absolute Error:\t\t{mae:.4f}")
