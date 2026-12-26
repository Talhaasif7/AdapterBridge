# Experiments

Each script writes `results/<name>.json` with its command, commit, seeds, library versions and raw numbers. `--smoke` runs a tiny version
that only shows the script works; its numbers mean nothing and are not kept.

    pip install -e .[train] matplotlib
    python experiments/quadratic.py          # 1. measured convergence and the theoretical bound
    python experiments/quadratic_chance.py   #    how often a finite average exceeds an exact bound
    python experiments/mnist.py --jobs 2     # 2. the MNIST setting of both papers
    python experiments/llm.py                # 3. Qwen2.5-0.5B on two GLUE tasks: needs a GPU, transformers and datasets
    python experiments/serving_rank.py --jobs 2   # 4. compiled rank against accuracy and weight error
    python experiments/make_tables.py        # rewrites the tables below

**Experiment 3 on a free Colab GPU:** choose a T4 runtime, clone the repository, run
`pip install -e .[train] transformers datasets matplotlib`, then `python experiments/llm.py`. All seven methods get the same six learning
rates, one run each, scored on 10% of the training set. Then three new seeds are trained at the best one. The result file is saved after
each method. If the session may end early, run the parts separately with `--tasks`, `--methods` and `--name`.

<!-- Everything below is written by experiments/make_tables.py. Do not edit it by hand. -->

## 1. Quadratic: measured rate and bound

Not yet run.

## 2. MNIST: pretrain on 0-4, fine-tune on 5-9, rank 1

Not yet run.

## 3. Qwen2.5-0.5B on RTE and MRPC

**Not yet run.** It needs a GPU. The script passes its `--smoke` test on a CPU.

## 4. What rank does a chain need at serving time? (MNIST)

Not yet run.
