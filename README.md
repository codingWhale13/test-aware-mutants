# Test-Aware Mutant Generation Using LLMs

This code repository accompanies the paper [*Beyond Rule-Based Mutation Testing: Test-Aware Mutant Generation Using Large Language Models*](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESEM.2026.49), accepted at [ESEM 2026](https://conf.researchr.org/track/eseiw-2026/eseiw-2026-esem---technical-track).

We propose *test-aware* mutant generation, in which a large language model (LLM) receives the problem statement, canonical solution and base tests in a single prompt, and must generate a nontrivial mutant that passes the base unit tests.

The data is publicly available on [Zenodo](https://zenodo.org/records/20195774).


## Setup

1. Install [`uv`](https://github.com/astral-sh/uv)
2. Install dependencies and activate the virtual environment:
```sh
cd test-aware-mutants
uv sync
source .venv/bin/activate
```


## Inspecting HumanEval and MBPP Datasets

Use `inspect_dataset.py` to extract the canonical code, base tests, and extended EvalPlus oracle tests into readable text files. The results are saved in the folder `dataset_inspection`. Examples:

```sh
# Inspect specific HumanEval problems, showing up to 20 of the extended test cases
python inspect_dataset.py --dataset humaneval --task-ids 0 17 42 --first-n 20

# Inspect a range of MBPP problems
python inspect_dataset.py --dataset mbpp --range 11 20

# Dump the entire HumanEval dataset
python inspect_dataset.py --dataset humaneval --all --out-dir full_humaneval_dump
```


## Generating Mutants

This repository implements mutant generation of HumanEval and MBPP problems, either with the traditional mutant generation tool mutmut or via test-aware LLM prompting.

### Protocol

Any mutant generator takes four inputs:
- `problem_statement`: English problem description (string)
- `canonical_solution`: Python code (string)
- `base_tests`: original HumanEval/MBPP tests (string)
- `args`: argparse args (dict)

It returns a list of mutants, each in the form of a dict which has one mandatory key:
- `mutated_code`: a modified version of `canonical_solution`

For each generated mutant, our pipeline determines one of the following non-overlapping `status` options:
- **INVALID**: Mutant crashes (syntax errors, missing imports, ...)
- **REJECTED**: Mutant is killed by a base test
- **SUCCESS**: Mutant passes base tests but is killed by an extended test
- **UNDETECTED**: Mutant passes all base tests and extended tests

### Generating Mutants Using mutmut

`mutmut/mutmut_mutant_generator.py` runs traditional mutation testing using [mutmut](https://github.com/boxed/mutmut) as a deterministic baseline to compare against LLM-generated mutants. For each problem, it generates all possible single-operator mutations, runs the base tests against each and records which mutants survive. Examples:

```sh
# First problem of HumanEval
python mutmut/mutmut_mutant_generator.py --dataset humaneval --limit 1

# Specific MBPP problems
python mutmut/mutmut_mutant_generator.py --dataset mbpp --task-ids 11 20 42

# Range of MBPP problems
python mutmut/mutmut_mutant_generator.py --dataset mbpp --range 11 20

# All problems in the HumanEval dataset
python mutmut/mutmut_mutant_generator.py --dataset humaneval --all
```

Results are saved to `results/run_<timestamp>_<dataset>_mutmut/`.

### Generating Mutants Using an LLM

Use `llm/llm_mutant_generator.py` to run either the test-aware or test-blind mutation pipeline. You can specify the dataset, the API provider, the specific model, the prompt variant, and the number of problems to evaluate. Available prompt IDs:
- `AGENT1-TA`: Test-aware prompt, encouraging reasoning by asking the model for a 'mental dry run'
- `AGENT1-TB`: Same as `AGENT1-TA` but without mentioning base tests in the prompt
- `AGENT2-TA`: Test-aware prompt with structured reasoning process
- `AGENT2-TB`: Same as `AGENT2-TA` but without mentioning base tests in the prompt

For example:
```sh
python llm/llm_mutant_generator.py \
  --dataset humaneval \
  --provider gemini \
  --model google/gemini-3-flash-preview \
  --prompt-id AGENT1-TA \
  --all
```

Results are saved to `results/run_<timestamp>_<dataset>_llm/`


## Evaluation

To reproduce our plots and qualitative analysis, first download the data from [Zenodo](https://zenodo.org/records/20195774).

Unzip and rename the folder to "results", then place it at the root of this repository.


### Plotting

Move the two folders with iterative prompting results outside the "results" folder to reproduce the main plots presented in our paper:
```sh
python evaluate/plot_mutmut_counts_per_task.py
python evaluate/plot_status.py
python evaluate/plot_rq1.py
python evaluate/plot_rq2.py
python evaluate/plot_rq3.py
```

To reproduce the success rate plot for iterative prompting, make sure to only have the following three subfolders in "results":
* "results/Gemini 3 Flash (iterative prompting)"
* "results/Gemini 3.1 Pro (iterative prompting)"
* "mutmut"

Then, run:
```sh
python evaluate/plot_rq1.py --plot-iterative
```


### Qualitative analysis

We used the following command to evaluate the Gemini3.1 results for AGENT1-TA.

```sh
python evaluate/qualitative_analysis_tool.py --input \
    "results/Gemini 3.1 Pro/AGENT1-TA/run_20260414_142519_humaneval_llm/undetected.jsonl" \
    "results/Gemini 3.1 Pro/AGENT1-TA/run_20260414_174900_mbpp_llm/undetected.jsonl" 
```


## Acknowledgements

Parts of this code were generated by GenAI (Gemini, Claude Code and Github Copilot).


## Citation

To cite this work, please use the following BibTeX:

```
@inproceedings{kiele2026mutation,
  author = {Kiele, Nils and Saad, Zainab and Wang, Zirui and Drew, Steve and Ebrahimi Kahou, Samira},
  title = {Beyond Rule-Based Mutation Testing: Test-Aware Mutant Generation Using Large Language Models},
  booktitle = {20th International Symposium on Empirical Software Engineering and Measurement (ESEM 2026)},
  year = {2026},
  doi = {10.4230/LIPIcs.ESEM.2026.49},
  URL = {https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESEM.2026.49},
}
```
