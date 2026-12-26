# Experiments

Each script writes `results/<name>.json` with its command, commit, seeds, library versions and raw numbers. `--smoke` runs a tiny version
that only shows the script works; its numbers mean nothing and are not kept.

    pip install -e .[train] matplotlib
    python experiments/quadratic.py          # 1. measured convergence and the theoretical bound
    python experiments/quadratic_chance.py   #    how often a finite average exceeds an exact bound
    python experiments/mnist.py --jobs 2     # 2. the MNIST setting of both papers, with the learning rate schedule of the authors' code
    python experiments/mnist.py --jobs 2 --constant-lr   #    the same with the fixed learning rate the papers describe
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

`python experiments/mnist.py --jobs 2`, commit `b16f5ba`, 22 minutes. Raw data: [results/mnist.json](results/mnist.json)

| Method | ours, mean ± std | ours, median | ours, constant learning rate | ours, optimizer reset at restarts | RAC-LoRA paper | Bernoulli-LoRA paper |
| --- | --- | --- | --- | --- | --- | --- |
| No fine-tuning | 35.2 ± 1.5 | 35.5 | 35.2 ± 1.5 | – | – | – |
| Full fine-tuning | 98.3 ± 0.2 | 98.3 | 98.4 ± 0.2 | – | 98.0 | 99.50 |
| LoRA, A random | 87.9 ± 0.7 | 88.2 | 87.9 ± 0.7 | – | 83.8 | 85.69 |
| COLA, A random | 93.9 ± 0.5 | 93.8 | 93.9 ± 0.5 | 94.4 ± 0.6 | 92.6 | 93.32 |
| Frozen A | 68.9 ± 6.5 | 66.7 | 68.9 ± 6.5 | – | 62.3 | 64.04 |
| RAC-LoRA, frozen A | 93.6 ± 0.5 | 93.4 | 93.6 ± 0.5 | 94.0 ± 0.5 | 92.0 | 93.02 |
| LoRA, B random | 90.1 ± 0.4 | 90.1 | 90.1 ± 0.4 | – | 87.0 | 89.82 |
| COLA, B random | 96.5 ± 0.1 | 96.5 | 96.5 ± 0.1 | 96.9 ± 0.2 | 96.2 | 96.55 |
| Frozen B | 69.3 ± 5.0 | 70.4 | 69.3 ± 5.0 | – | 81.6 | 74.52 |
| RAC-LoRA, frozen B | 96.5 ± 0.2 | 96.5 | 96.5 ± 0.2 | 96.7 ± 0.2 | 96.1 | 96.49 |
| Bernoulli-LoRA, p=0.5 | 95.5 ± 0.3 | 95.6 | 95.5 ± 0.3 | 96.1 ± 0.2 | – | – |
| Bernoulli-LoRA, p=0.99 | 96.5 ± 0.1 | 96.5 | 96.5 ± 0.1 | 96.7 ± 0.2 | – | 96.46 |

Test accuracy in percent, 5 seeds. The papers' columns are copied from their Table 3; the Bernoulli-LoRA paper
reports medians of 20 seeds.

**What it shows**

* Restarting helps a lot at rank 1, and every low-rank method stays below full fine-tuning.
* RAC-LoRA beats LoRA but is not more accurate than COLA, which trains both factors: 96.46 against
  96.52 with B sampled, 93.56 against 93.88 with A sampled.
  What it offers instead is fewer trained parameters, and a convergence theorem for gradient descent.
* Bernoulli-LoRA with p = 0.5 lands between the two RAC-LoRA variants. With p = 0.99 it matches the better one.
* Resetting the optimizer at each restart, which the authors' code does not do, was slightly better on average for every method.

**Differences from the papers**

* COLA, RAC-LoRA and Bernoulli-LoRA are within 0.5 points of the Bernoulli-LoRA paper's medians.
* A frozen factor without restarts depends on one random direction for the whole run, so the seed matters: our standard deviations
  are 6.5 and 5.0, and the Bernoulli-LoRA paper reports 6.9 and 7.2. The RAC-LoRA paper's 81.6 is still
  above our best seed, 73.2. It gives no spread for this table, and we do not know the reason.
* Our plain LoRA is better than in both papers, most of all with A sampled. We do not know why. Known differences in the setup are listed at the
  top of `mnist.py`. The learning rate schedule is not the reason: with a constant rate every low-rank run gives exactly the same accuracy.

## 3. Qwen2.5-0.5B on RTE and MRPC

**Not yet run.** It needs a GPU. The script passes its `--smoke` test on a CPU.

## 4. What rank does a chain need at serving time? (MNIST)

`python experiments/serving_rank.py --jobs 1`, commit `b7a9373`, 31 minutes. Raw data: [results/serving_rank.json](results/serving_rank.json)

| Trained with | r | T | merged | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 | k for accuracy −0.5 | k for 1% weight error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA trained at rank k | k | – | – | 89.8 | 94.7 | 96.7 | 97.5 | 98.0 | 98.4 | 98.6 | – | – |
| Full fine-tuning | – | – | 98.3 | 45.1 | 69.1 | 81.5 | 92.9 | 97.0 | 98.2 | 98.3 | 32 | 64 |
| RAC-LoRA, frozen B | 1 | 5 | 93.2 | 59.1 | 77.0 | 91.7 | 93.2 | 93.2 | 93.2 | 93.2 | 8 | 8 |
| RAC-LoRA, frozen B | 1 | 50 | 96.5 | 49.0 | 66.8 | 91.3 | 95.3 | 96.3 | 96.5 | 96.5 | 16 | 64 |
| RAC-LoRA, frozen B | 4 | 5 | 97.2 | 48.4 | 73.3 | 92.1 | 96.3 | 97.2 | 97.2 | 97.2 | 16 | 32 |
| RAC-LoRA, frozen B | 4 | 50 | 98.0 | 57.8 | 72.6 | 89.6 | 95.7 | 97.1 | 97.9 | 98.0 | 32 | 64 |
| Bernoulli-LoRA, p=0.5 | 1 | 5 | 90.3 | 57.3 | 60.7 | 86.2 | 90.3 | 90.3 | 90.3 | 90.3 | 8 | 8 |
| Bernoulli-LoRA, p=0.5 | 1 | 50 | 95.6 | 52.3 | 67.8 | 81.4 | 92.0 | 94.8 | 95.6 | 95.6 | 32 | 64 |
| Bernoulli-LoRA, p=0.5 | 4 | 5 | 96.5 | 54.0 | 63.3 | 77.7 | 91.8 | 96.3 | 96.5 | 96.5 | 16 | 32 |
| Bernoulli-LoRA, p=0.5 | 4 | 50 | 98.0 | 56.8 | 72.4 | 86.0 | 94.6 | 96.8 | 97.7 | 98.0 | 32 | 64 |
| COLA, B random | 1 | 5 | 94.4 | 72.5 | 87.0 | 93.1 | 94.4 | 94.4 | 94.4 | 94.4 | 8 | 8 |
| COLA, B random | 1 | 50 | 96.5 | 49.6 | 68.1 | 92.0 | 95.3 | 96.3 | 96.6 | 96.5 | 16 | 64 |
| COLA, B random | 4 | 5 | 97.3 | 52.0 | 72.0 | 92.4 | 96.4 | 97.2 | 97.3 | 97.3 | 16 | 32 |
| COLA, B random | 4 | 50 | 98.0 | 58.0 | 71.9 | 90.1 | 95.8 | 97.1 | 98.0 | 98.0 | 32 | 64 |

Test accuracy in percent after compiling to rank k, mean of 3 seeds. All runs train for 50 epochs; T is the number of blocks. The last two columns are the smallest tested k whose mean accuracy is within 0.5 points of the merged model, and whose worst layer has a relative weight error of at most 1%. The first row is not compiled: it is plain LoRA, trained at each rank from the start.

![Serving rank](results/serving_rank.png)

**What it shows**

* **Plain LoRA trained at the serving rank beats every compiled chain at all 7 ranks.** At rank 16 it reaches
  98.0, the best compiled chain 97.2. If you can afford to train at the serving rank, do that.
* A chain can still help when only a small rank fits in training. RAC-LoRA with r = 1 and T = 50, compiled to rank 16, reaches
  96.3; LoRA trained at rank 1 reaches 89.8.
* The rank needed is below the limit r·T of these long chains, but it grows with their length: compare T = 5 and T = 50.
* Weight error is a very cautious guide to accuracy. Cutting that same chain to rank 16 moves its accuracy from 96.5 to
  96.3, although 21% of its update (in Frobenius norm) is gone.

This is one small task and network. The learning rate was the same everywhere and was not tuned per rank. With the scale fixed at
1, a higher rank also means larger steps, for LoRA and chains alike.
