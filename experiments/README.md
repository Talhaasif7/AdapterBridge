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

`python experiments/quadratic.py`, commit `cfb4cd9`, 20 minutes. Raw data: [results/quadratic.json](results/quadratic.json)

| L/μ | r | p | λ_min | measured factor per block | bound | blocks measured | mean above bound + 3 s.e.? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 0.0 | 0.100 | 0.8993 | 0.9000 | 300 | no |
| 1 | 1 | 0.5 | 0.075 | 0.9239 | 0.9250 | 300 | no |
| 1 | 1 | 1.0 | 0.050 | 0.9505 | 0.9500 | 300 | yes |
| 1 | 2 | 0.0 | 0.200 | 0.7901 | 0.8000 | 195 | no |
| 1 | 2 | 0.5 | 0.150 | 0.8459 | 0.8500 | 274 | no |
| 1 | 2 | 1.0 | 0.100 | 0.8985 | 0.9000 | 300 | no |
| 1 | 5 | 0.0 | 0.500 | 0.4823 | 0.5000 | 63 | no |
| 1 | 5 | 0.5 | 0.375 | 0.6156 | 0.6250 | 94 | no |
| 1 | 5 | 1.0 | 0.250 | 0.7447 | 0.7500 | 156 | no |
| 10 | 1 | 0.0 | 0.100 | 0.9654 | 0.9900 | 300 | no |
| 10 | 1 | 0.5 | 0.075 | 0.9709 | 0.9925 | 300 | no |
| 10 | 1 | 1.0 | 0.050 | 0.9776 | 0.9950 | 300 | no |
| 10 | 2 | 0.0 | 0.200 | 0.9422 | 0.9800 | 300 | no |
| 10 | 2 | 0.5 | 0.150 | 0.9530 | 0.9850 | 300 | no |
| 10 | 2 | 1.0 | 0.100 | 0.9646 | 0.9900 | 300 | no |
| 10 | 5 | 0.0 | 0.500 | 0.8808 | 0.9500 | 300 | no |
| 10 | 5 | 0.5 | 0.375 | 0.9056 | 0.9625 | 300 | no |
| 10 | 5 | 1.0 | 0.250 | 0.9317 | 0.9750 | 300 | no |

Mean over 30 seeds, 300 blocks. A smaller factor is faster. The measured factor and the last column use only the blocks whose mean loss is above 1e-20 of the first one: below that, double precision leaves mostly rounding noise.

![Quadratic](results/quadratic.png)

For L/μ = 1 the bound is an equality, so an average over finitely many seeds can fall on either side of it. A simulation of the theory itself, without this library, flags 3.0% of batches of 30 seeds in the same way. Over all its 9000 runs, the mean divided by the bound is between 0.996 and 1.000 ([results/quadratic_chance.json](results/quadratic_chance.json)).

## 2. MNIST: pretrain on 0-4, fine-tune on 5-9, rank 1

Not yet run.

## 3. Qwen2.5-0.5B on RTE and MRPC

**Not yet run.** It needs a GPU. The script passes its `--smoke` test on a CPU.

## 4. What rank does a chain need at serving time? (MNIST)

Not yet run.
