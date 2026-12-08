# Multilingual NLP: cultural items and archaic Italian

<p align="center">
  <img src="docs/media/cultural_graphs.gif" width="820" alt="Pizza, caponata and potato as graphs of 10 Wikipedia editions filling in node by node, then labelled representative, exclusive and agnostic"/>
</p>

<p align="center"><sub>How cultural is an item? Pizza has long articles in 168 Wikipedia editions, caponata exists in 30 and is longest in Italian, potato is everywhere. The graph model reads exactly this: one node per edition, real data fetched by the repository's own code.</sub></p>

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch_Geometric-GIN-3C2179)
![Transformers](https://img.shields.io/badge/🤗_Transformers-4.52-FFD21E)
![LoRA](https://img.shields.io/badge/PEFT-LoRA-555555)
![Tests](https://img.shields.io/badge/tests-9%20passed-2E7D32)

Two projects from the Multilingual NLP course at Sapienza University of Rome (2024/25), in one repository:

| | Task | What we built | Result |
|---|---|---|---|
| 🌍 [**Cultural items**](#-1-cultural-items-agnostic-representative-or-exclusive) | Is a Wikidata item *cultural agnostic*, *representative* or *exclusive*? | A fine-tuned ELECTRA-small on text, and a **graph neural network on how the item is covered across 10 Wikipedia editions**, with no language model | 80.7 % and 75.3 % accuracy on the 300 validation items |
| 📜 [**Archaic to modern Italian**](#-2-archaic-to-modern-italian) | Rewrite sentences of the 1200s-1300s in modern Italian | Machine translation through pivot languages, LoRA fine-tuning on 67 sentences we annotated in four languages, 4-bit LLMs with few-shot prompts, and **two LLMs as judges checked against our own scores** | Minerva-7B best (4.10 / 5); LLM judges agree only moderately with humans |

---

## 🌍 1. Cultural items: agnostic, representative or exclusive?

Is *pizza* tied to one culture? Is *imam*? Is *FC Bayern Munich*? Each Wikidata item has to be labelled **cultural agnostic** (known the same way everywhere), **cultural representative** (born in one culture, known everywhere) or **cultural exclusive** (known mostly inside one culture).

We trained two very different models:

- **Transformer.** `google/electra-small-discriminator` fine-tuned on the item name, its short description and the English Wikipedia extract, joined with special tokens (`<item>`, `<description>`, `<enwiki>`). ELECTRA-small matched larger models (BERT, XLM-R, DistilBERT) at a fraction of the cost, and adding the extract lifted accuracy from at most 71 % to 80 %.
- **Graph neural network, without a language model.** We query Wikidata and Wikipedia and describe how the item is covered in the 10 most common editions: article length, images, templates, categories, links and redirects. **Each item becomes a graph** with one node per edition. Edges join the editions whose articles tend to exist together (IoU of their presence over the training set, plus a maximum spanning tree so the graph stays connected). A GIN network (Xu et al., 2019) with DeeperGCN-style residual blocks (Li et al., 2020) reads the graph. A small MLP handles the global features (type, subcategory, number of sitelinks), and the two are merged before the classifier. Hyperparameters were tuned with Optuna.

<p align="center">
  <img src="docs/media/graphnet.png" width="340" alt="GraphNet: fully connected block for the global features, GINConv and global mean pooling for the graph, merged by a fully connected block"/>
</p>

<p align="center"><sub>GraphNet, from our presentation: global features through a fully connected block, the edition graph through GIN layers and mean pooling, then merged.</sub></p>

**Results** on the validation set (300 items), computed from the confusion matrices of the report:

| Model | Input | Accuracy | Macro F1 |
|---|---|---|---|
| ELECTRA-small, fine-tuned | name + description + English extract | **80.7 %** | **0.80** |
| GNN (GIN, 4 layers, 141 units) | Wikipedia coverage graph + global features | 75.3 % | 0.74 |

- The graph model, with no pretraining and no text, ends only about 5 points behind the transformer. How an item is covered across languages already says a lot about its cultural scope.
- Most errors of both models fall between *representative* and *exclusive*, the two classes that overlap by definition. The GNN also confuses *representative* with *agnostic* (25 of 107).
- The report gave 74.4 % for the GNN: that is the class-balanced accuracy logged by `torchmetrics`. Plain accuracy from the same confusion matrix is 75.3 %.

## 📜 2. Archaic to modern Italian

<p align="center">
  <img src="docs/media/archaic_to_modern.gif" width="720" alt="Two archaic Italian sentences and their modern versions by opus-mt, a fine-tuned M2M100 and Minerva-7B, with the human score of each"/>
</p>

<p align="center"><sub>Real outputs on two test sentences. opus-mt reads <i>pistola</i> (epistle) as a pistol and <i>allumina</i> (illuminates) as aluminium. Scores are human judgements, 1 to 5.</sub></p>

The texts come from the 13th and 14th centuries: *"Et se l'occhio è nobile membro del corpo dell'uomo, dunque la salutazione è nobile parte della pistola…"*. Translating them needs more than word substitution: syntax, meaning and style all shift.

**Data.** We split the sentences provided by the course into 67 for training, 9 for validation and 20 for testing. We then **wrote a modern version of every training and validation sentence in four languages**: Italian, English, French and Catalan. French and Catalan share many roots and constructions with medieval *volgare*; English is the language most models know best.

**What we tried:**

- **Machine translation**, zero-shot: `Helsinki-NLP/opus-mt` and `facebook/m2m100_1.2B`, with a round trip through English.
- **M2M100 fine-tuned with LoRA**, one model per target language: archaic → modern Italian directly, or through English, French or Catalan and back.
- **A grammar refiner** (`vennify/t5-base-grammar-correction`) applied to the English pivot, once or three times in a row.
- **Decoder-only LLMs loaded in 4 bits**, with chat prompts and two examples:
  - Qwen2.5-1.5B and Qwen3-1.7B (in thinking mode);
  - Gemma-3-4B with three prompts (default, literature teacher, linguistic editor);
  - Minerva-7B, a model pretrained on Italian and English. Prompts in Italian use emphasis words such as *DEVE* (MUST) and *SOLO* (ONLY), following Bsharat et al. (2023).
- **LLM-as-a-judge.** `Unbabel/M-Prometheus-7B` and `gemini-2.0-flash` score every translation from 1 to 5 against the same rubric. **We scored all 320 translations ourselves** to check how far the judges can be trusted.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/judges_dark.png">
    <img src="docs/media/judges_light.png" width="820" alt="Mean score of 16 systems by human judgement, Prometheus-7B and Gemini-2.0-flash"/>
  </picture>
</p>

**What came out:**

- **Minerva-7B wins** with 4.10 / 5, just ahead of Gemma-3-4B with the default prompt (4.05). Training on Italian pays off on Italian style.
- **Fine-tuning on 67 sentences transforms M2M100**: from 2.65 zero-shot to 3.65 directly and **3.80 through French**, the best pivot; English gives 3.45 and Catalan 3.20.
- **The refiner does not help**: 3.45 → 3.40 with one pass, 3.10 with three passes.
- **The thinking mode of Qwen3 did not help**: Qwen2.5 scores 3.20, Qwen3 in thinking mode 3.10.
- **LLM judges agree with humans only moderately**:

  | Judge | Spearman ρ | Quadratic Cohen's κ | MAE |
  |---|---|---|---|
  | Prometheus-7B | 0.36 | 0.38 | 0.79 |
  | Gemini-2.0-flash | 0.47 | 0.48 | 0.88 |

  Both are too kind to weak systems: opus-mt gets 2.45 from us but 3.05 from Prometheus. Gemini follows our scores more closely (higher ρ and κ), but when it disagrees it is further off (higher MAE): on the fine-tuned M2M100 via French it gives 3.25 where we give 3.80.

## 🔍 Re-tested in 2026

Before publishing I re-ran what can run on a laptop CPU and compared it with what we reported.

- **Judge agreement (Table 1 of the report).** Recomputed from the 320 saved scores, it matches to the fourth decimal (`tests/test_judge_agreement.py`).
- **opus-mt round trip.** Re-run on the 20 test sentences, **it gives the same 20 outputs** we saved in 2025. This needs `transformers` 4.x: version 5 removed the `translation` pipeline, so the version is now pinned.
- **Graph model.** I loaded the original checkpoint and rebuilt the test features from the live Wikipedia APIs. That surfaced the first two problems below.
- **Not re-run:**
  - ELECTRA and GNN training: the course dataset is gated on Hugging Face;
  - the 4-bit LLMs, M2M100 1.2B and the judges: they need a GPU and API keys.

## 🛠️ Fixes

Each fix is its own commit and has a test that fails on the old code.

1. **The GNN received its node features in a random order.** `SimilarityGraph.get_graphs` built the per-node feature vector by iterating over a Python `set` of strings. Python randomises string hashing in every process, so the order of the 7 features changed between the session that trained the model and the one that loaded it. The notebook suggests skipping tuning and loading the checkpoint, so this was the normal path.

   I loaded the original checkpoint in different Python processes, with the same inputs: **21-33 % of the 300 test predictions changed**. The suffixes are now sorted. The old checkpoint was trained with an unknown order, so it has to be retrained.
2. **Wikimedia now answers 403** to requests without a descriptive User-Agent ([policy](https://meta.wikimedia.org/wiki/User-Agent_policy)). The data collection sends one now.
3. **Validation and test extraction crashed** when the training set came from the cache: the 10 common editions were computed only while downloading it. They are now read back from the cached columns.
4. **The Minerva fine-tuning never saw the archaic sentences.** The chat prompts (instruction + two examples + sentence) are 160-195 tokens long but were truncated to 64. The target was also placed position by position against the prompt instead of after it. **In 0 of the 67 training examples was the sentence still in the input**, which explains why the "fine-tuned" Minerva is no better than the original.

   `fine_tuning.causal_lm_examples` now puts the answer after the prompt, scores only the answer tokens and refuses to truncate. `compute_metrics` compares each logit with the *next* token. **Not re-trained**: it needs a GPU.
5. **API keys are read from the environment** (`GEMINI_API_KEY`) instead of the source code.

## 🗂️ Repository layout

```
cultural-items/              Homework 1
  task1.ipynb                ELECTRA-small classifier
  task2.ipynb                graph model: data collection, Optuna tuning, evaluation
  modules/dataset.py         async Wikidata / Wikipedia feature extraction
  modules/graph.py           IoU similarity graph, per-item graphs
  modules/models_creation.py GraphNet (GIN + MLP, Lightning) and transformer metrics
  data/dataset/test.csv      test items (train and validation come from the Hub)
archaic-to-modern/           Homework 2
  main.ipynb                 every experiment, in order
  modules/                   translation, refinement, text generation, LoRA fine-tuning, LLM judges
  data/dataset/              train / val (archaic + it, en, ca, fr) and test sentences
  data/output/               the 16 systems' translations with human, Prometheus and Gemini scores
scripts/                     judge agreement table and the figures of this README
tests/, */tests/             9 tests
```

## ▶️ Run it

```bash
./install.sh --cpu              # or ./install.sh for the default CUDA wheels
source .venv/bin/activate

# tests (each homework imports its code as `modules`, so they run from their own folder)
(cd cultural-items && python -m pytest tests)
(cd archaic-to-modern && python -m pytest tests)
python -m pytest tests

python scripts/judge_agreement.py      # Table 1 and the mean score of every system
```

- **Notebooks.** Open them from their own folder; the first cells are only for Google Colab.
- **Cultural items.** The dataset [`sapienzanlp/nlp2025_hw1_cultural_dataset`](https://huggingface.co/datasets/sapienzanlp/nlp2025_hw1_cultural_dataset) is gated: request access and run `huggingface-cli login` first.
- **Archaic to modern.** The Gemini judge needs `export GEMINI_API_KEY=...`. The 4-bit models need a CUDA GPU.

## 👥 My contribution

Team project. I worked across both projects:
- data collection from Wikidata and Wikipedia;
- the graph and transformer models;
- the translation pipelines;
- LLM prompting and fine-tuning;
- the evaluation with LLM judges;
- the annotation of the modern versions.

This repository is a curated copy of our two homework repositories. The history is rebuilt to be readable; the fixes and the re-tests are new.

## 🙏 Credits

- **Federico Urbini**, **Valerio Massimo Carioti**.
- Multilingual Natural Language Processing course (Prof. Roberto Navigli), Sapienza University of Rome. Homework datasets provided by the course.
- References:
  - Xu et al., *How Powerful Are Graph Neural Networks?*, 2019;
  - Li et al., *DeeperGCN: All You Need to Train Deeper GCNs*, 2020;
  - Bsharat et al., *Principled Instructions Are All You Need for Questioning LLaMA-1/2, GPT-3.5/4*, 2023.
