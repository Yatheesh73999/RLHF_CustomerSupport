# RLHF Customer Support Experiment

A small, notebook-based experiment showing how human preference judgments can be used to fit a reward model and explore policy optimization for customer-support responses. The examples focus on refund requests, damaged items, and duplicate charges.

This is a practical, synthetic demonstration - not a production support bot or a fine-tuning run on a large language model. The response ratings and policy-learning examples are illustrative.

## What the notebook does

[`RLHF.ipynb`](./RLHF.ipynb) walks through the experiment:

1. Creates customer-support prompt/response pairs and a reviewer template.
2. Loads two reviewers' ratings and A/B/TIE choices, validates the files, and reports reviewer agreement. Any disagreements must be resolved in the notebook's `resolutions` dictionary.
3. Fits a logistic-regression reward model from the resolved preference pairs, using five response features: accuracy, helpfulness, completeness, tone, and compliance.
4. Evaluates the model on held-out pairs, then uses its learned weights in a toy policy-learning experiment.
5. Compares learning rates and KL divergence, illustrates reward hacking, and compares model preferences with human judgments on three unseen pairs.

## Run it

Use Python 3 with Jupyter installed. From the project directory:

```bash
python -m venv .venv
```

Activate the virtual environment, then install the notebook dependencies:

```bash
python -m pip install jupyter numpy pandas matplotlib scikit-learn
```

Start Jupyter and open the notebook:

```bash
jupyter notebook RLHF.ipynb
```

Run the cells from top to bottom. Before running the review-loading cell, make sure `reviewer_1.csv` and `reviewer_2.csv` contain one row for every prompt, ratings from 1 to 5 for each feature and candidate, and an `A`, `B`, or `TIE` choice. The notebook checks that the prompt IDs and response text match the original pairs. Resolve any reviewer disagreements in `resolutions`; at least four resolved, non-tied pairs are needed for the train/test split. The final comparison also prompts for a human A/B/TIE judgment on each unseen pair.

The notebook writes generated files to `rlhf_outputs/` and creates `rlhf_experiment_outputs.zip` in the project directory.

## Project files

- `RLHF.ipynb` - experiment and analysis.
- `21721269-RLHF_Practical_Lab_Guide_1.docx` - accompanying practical lab guide.
- `reviewer_1.csv`, `reviewer_2.csv` - reviewer judgments used by the notebook.
- `reviewer_template.csv` - CSV template for collecting judgments.
- `rlhf_outputs/` - experiment summaries, preference data, predictions, reward weights, metrics, and plots.
- `rlhf_experiment_outputs.zip` - archived experiment outputs.

## Generated outputs

The notebook saves the summary and preference data (`experiment_summary.json`, `human_preferences.json`, and `review_decisions.csv`); `sft_dataset.json`; held-out predictions and unseen-pair comparisons; reward weights; learning-rate, KL, reward-hacking, and toy-policy results; and the `reward_weights.png` and `policy_learning_curves.png` plots.
