# Hi3Doc

Hi3Doc is a hierarchical framework for multimodal long-document understanding. It models documents at three semantic levels, `chunk`, `page`, and `element`, and combines a chunk-level semantic branch with an element-level feature branch for evidence retrieval.

This repository contains the code used to build the Hi3Doc pipeline described in the paper **"Hi3Doc: Hierarchical Tri-Level Representations for Multimodal Long-Document Understanding"**.

## Overview

Real-world document QA is difficult for two reasons:

- documents are long, and relevant evidence may span many pages;
- evidence is multimodal, including text, tables, figures, charts, layouts, and images.

Hi3Doc addresses both issues with a unified hierarchical pipeline:

1. `Hi3-HPC` builds page summaries and groups consecutive pages into semantically coherent chunks.
2. `Hi3-LAE` encodes page-level visual content into dense element-aware representations.
3. A `dual-branch retriever` combines chunk-level semantic retrieval and element-level feature retrieval.
4. Retrieved pages are passed to a multimodal QA model for final answer generation.

According to the paper, Hi3Doc is evaluated on `MMLongBench-Doc`, `LongDocURL`, `DUDE`, and `SlideVQA`, and shows strong gains on both retrieval and end-to-end QA, especially for cross-page and multimodal evidence.

## Method Summary

### 1. Page-Level Representation

Each document page is first converted into an element-aware textual summary by a large vision-language model. In the current codebase, `HPC/single_page_summary.py` uses `Qwen2.5-VL` to generate page summaries from page images.

### 2. Chunk-Level Representation: Hi3-HPC

Hi3-HPC captures inter-page continuity. It groups consecutive pages into coherent topical chunks and produces chunk summaries that describe both:

- the semantic topic of the chunk;
- visually rich elements such as tables, charts, figures, and diagrams.

The current implementation follows a two-step chunking strategy:

- batch-level grouping over consecutive pages;
- boundary refinement between adjacent batches.

### 3. Element-Level Representation: Hi3-LAE

Hi3-LAE focuses on fine-grained visual evidence inside pages. This repository includes indexing and retrieval scripts for multiple visual retrievers, including:

- `ColPali`
- `ColBERT`
- `VisRAG`-style / V-RAG-style baselines in `LAE`

These representations are intended to complement chunk-level semantics with local multimodal cues.

### 4. Dual-Branch Retrieval

Hi3Doc retrieves evidence with two complementary branches:

- a semantic branch over chunk summaries;
- a feature branch over page/element embeddings.

The final candidate page set is obtained by merging the outputs of both branches at the page level. In this repository:

- the chunk branch is implemented in `HPC/semantic_retrieval_stage1.py` and `HPC/semantic_retrieval_stage2.py`;
- branch fusion is implemented in `HPC/dual_branch_merge.py`;
- the element branch is implemented through the indexing and retrieval scripts under `LAE/index_scripts` and `LAE/retrieval_scripts`.

## Repository Structure

```text
Hi3DOC/
├── HPC/
│   ├── single_page_summary.py       # page-level summarization with Qwen2.5-VL
│   ├── LLM_guided_chunk.py          # LLM-guided chunk construction
│   ├── semantic_retrieval_stage1.py # chunk-level coarse retrieval
│   ├── semantic_retrieval_stage2.py # page-level pruning/refinement
│   ├── dual_branch_merge.py         # merge semantic and visual branches
│   └── cmd.sh                       # example pipeline commands
├── LAE/
│   ├── index_scripts/               # build indexes or embeddings
│   ├── retrieval_scripts/           # retrieve pages from visual indexes
│   └── cli_utils.py
├── preprocess/
│   └── convert_pdf2img.py           # convert PDFs into page images
├── eval/
│   ├── test.py                      # end-to-end QA evaluation
│   ├── cmd.sh                       # example evaluation command
│   └── model/                       # QA backends (Qwen, InternVL, GPT, DocOwl, ...)
└── CVPR26_Hi3Doc_V5.pdf             # paper draft used for this implementation
```

## Environment

The codebase depends on Python and several GPU-oriented multimodal libraries. Based on the current implementation, you will likely need:

- `torch`
- `transformers`
- `accelerate`
- `tqdm`
- `Pillow`
- `PyMuPDF` / `fitz`
- `pytesseract`
- `openai`
- `torchvision`
- `colbert-ai`
- `colpali-engine`
- `jsonlines`

Some scripts also assume:

- one or more CUDA GPUs;
- local checkpoints for models such as `Qwen2.5-VL`, `InternVL2.5`, `ColPali`, or `ColBERT`;
- valid API credentials when using remote LLM services.

Because model paths and runtime environments are hard-coded in several scripts, you will usually need to adapt local paths before running experiments.

## Data Preparation

### 1. Convert PDFs to page images

```bash
python preprocess/convert_pdf2img.py \
  --doc_path PATH/TO/PDF_DIRS \
  --imgs_root PATH/TO/IMG_DIRS \
  --dpi 300
```

Expected image layout:

```text
PATH/TO/IMG_DIRS/
├── doc_a/
│   ├── page_1.jpg
│   ├── page_2.jpg
│   └── ...
├── doc_b/
│   ├── page_1.jpg
│   └── ...
```

### 2. Prepare QA files

Most scripts expect `.json` or `.jsonl` QA files with fields such as:

- `question`
- `doc_no` / `doc_id` / `docId` / `deck_name`
- optionally `evidence_pages`

Different datasets use different document-id keys. The mapping logic is handled in `eval/test.py`.

## Running Hi3-HPC

The example pipeline is already summarized in `HPC/cmd.sh`.

### Step 1. Generate page summaries

```bash
python3 HPC/single_page_summary.py \
  --img_root PATH/TO/DOC_IMAGE_DIRS \
  --summary_root PATH/TO/PAGE_SUMMARY_DIRS \
  --vllm_path PATH/TO/QWEN2.5-VL \
  --start_index 0
```

### Step 2. Build semantic chunks

```bash
python3 HPC/LLM_guided_chunk.py \
  --summary_root PATH/TO/PAGE_SUMMARY_DIRS \
  --chunk_root PATH/TO/CHUNK_DIRS \
  --api_key YOUR_API_KEY \
  --base_url YOUR_BASE_URL \
  --model YOUR_LLM_MODEL \
  --n_proc 4
```

### Step 3. Chunk-level retrieval

```bash
python3 HPC/semantic_retrieval_stage1.py \
  --chunk_root PATH/TO/CHUNK_DIRS \
  --qa_path PATH/TO/QA_JSONL_OR_JSON \
  --output_path PATH/TO/stage1_output.jsonl \
  --api_key YOUR_API_KEY \
  --base_url YOUR_BASE_URL \
  --model YOUR_LLM_MODEL
```

### Step 4. Page pruning / refinement

```bash
python3 HPC/semantic_retrieval_stage2.py \
  --chunk_retrieval_path PATH/TO/stage1_output.jsonl \
  --summary_root PATH/TO/PAGE_SUMMARY_DIRS \
  --output_path PATH/TO/stage2_output.jsonl \
  --api_key YOUR_API_KEY \
  --base_url YOUR_BASE_URL \
  --model YOUR_LLM_MODEL \
  --n_proc 5
```

## Running Hi3-LAE

The repository includes multiple indexing and retrieval backends. Two representative examples are shown below.

### ColPali indexing

```bash
python LAE/index_scripts/index_colpali.py \
  --img_root PATH/TO/DOC_IMAGE_ROOT \
  --output_root PATH/TO/COLPALI_EMBED_ROOT
```

### ColPali retrieval

```bash
python LAE/retrieval_scripts/colpali_retrieval.py \
  --qa_path PATH/TO/QA_JSONL_OR_JSON \
  --embed_root PATH/TO/COLPALI_EMBED_ROOT \
  --output_path PATH/TO/COLPALI_RESULTS.jsonl
```

### ColBERT indexing

```bash
python LAE/index_scripts/index_colbert.py \
  --pdf_dir PATH/TO/PDF_DIR \
  --tmp_root PATH/TO/TMP_ROOT
```

### ColBERT retrieval

```bash
python LAE/retrieval_scripts/colbert_retrieval.py \
  --qa_path PATH/TO/QA_JSONL_OR_JSON \
  --index_root PATH/TO/COLBERT_INDEX_ROOT \
  --output_path PATH/TO/COLBERT_RESULTS.jsonl
```

## Merging Both Branches

After obtaining one result file from the visual branch and another from the semantic branch, merge them with:

```bash
python HPC/dual_branch_merge.py \
  --qa_path PATH/TO/QA_JSONL_OR_JSON \
  --branch1_path PATH/TO/VISUAL_BRANCH_RESULTS.jsonl \
  --branch2_path PATH/TO/SEMANTIC_BRANCH_RESULTS.jsonl \
  --output_path PATH/TO/MERGED_RESULTS.jsonl \
  --branch1_key colpali_pred \
  --branch2_key kept_pages \
  --branch1_topk 3 \
  --branch1_offset 1 \
  --output_key combined_pred
```

## End-to-End QA Evaluation

Once candidate pages are ready, use `eval/test.py` to call a multimodal QA model on the retrieved pages.

Example:

```bash
python eval/test.py \
  --model_name MODEL_NAME \
  --dataset_name slidevqa \
  --qa_path PATH/TO/RETRIEVAL_RESULTS.json \
  --img_root PATH/TO/DOC_IMAGES \
  --retrieval_key combined_pred \
  --topk 10000000 \
  --res_path PATH/TO/QA_RESULTS.json
```

Supported QA backends in `eval/model` currently include:

- `GPT`-style API models
- `Qwen2.5-VL`
- `InternVL2.5`
- `DocOwl`

## Main Experimental Findings

From the paper, Hi3Doc reports:

- strong retrieval gains on `MMLongBench-Doc`, `LongDocURL`, `SlideVQA`, and `DUDE`;
- particularly large improvements on cross-page evidence retrieval;
- consistently better end-to-end VQA accuracy when paired with multiple understanding models;
- robust performance across text, layout, chart, table, and image grounded questions.

In particular, the paper highlights that Hi3Doc achieves the best overall QA accuracy when paired with strong multimodal readers such as `GPT-5 mini` and `GPT-4.1 mini`, and that the gains are most visible on long, cross-page reasoning problems.

## Notes and Current Limitations

- Several paths are hard-coded for the original research environment and must be replaced locally.
- The repository currently provides scripts rather than a fully packaged training/evaluation framework.
- Some scripts assume specific dataset field names and directory layouts.
- API-based stages require user-provided credentials and endpoints.
- A complete dependency lockfile is not included in the current repository.

## Citation

If you find this repository useful, please cite the Hi3Doc paper once the public version is released.

```bibtex
@misc{hi3doc2026,
  title={Hi3Doc: Hierarchical Tri-Level Representations for Multimodal Long-Document Understanding},
  year={2026},
  note={CVPR 2026 submission / public metadata to be updated}
}
```

## Acknowledgment

This repository builds on recent multimodal document understanding and retrieval tools, including models and pipelines related to `Qwen2.5-VL`, `InternVL2.5`, `ColPali`, and `ColBERT`.
