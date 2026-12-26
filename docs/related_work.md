# Related work

Our question: **what adapter rank does a chain-trained model need at serving time, and how does that depend on the chain
length?** The search was done on 26 December 2026 with web search and arXiv abstracts. It is not a systematic review.
Papers marked (abstract) were not read in full.

## What is already known, and not claimed here

| Work | What it does | Difference |
|---|---|---|
| **LoRA-Squeeze**, Vulić et al., [2602.10993](https://arxiv.org/abs/2602.10993) (abstract) | Trains LoRA at a high rank, then compresses it to a lower one with a randomised SVD, after or during training | Closest work. The source is one LoRA of a chosen rank, not a chain whose rank grows with the number of restarts |
| **PHLoRA**, Vasani et al., [2509.10971](https://arxiv.org/abs/2509.10971) (abstract) | Extracts a LoRA adapter from a fully fine-tuned checkpoint by a low-rank decomposition of the weight difference | Closest work. It needs the dense difference and starts from full fine-tuning, which is our reference curve |
| **PARA**, Kumaravelu et al., [2604.27796](https://arxiv.org/abs/2604.27796) (abstract) | Compresses a LoRA with one singular value threshold across layers, giving a different rank per layer | We use one rank for all layers, since that is what every supported engine accepts |
| **LoRA on a Budget**, Li and Voigt, [2610.36386](https://arxiv.org/abs/2610.36386) (abstract) | Allocates ranks across layers and adapters by measured effect on the function; reports that spectral error alone does not tell how much compression an adapter tolerates | Supports our warning that the certificate is about weights, not accuracy |
| **Compress then Merge**, He et al., [2606.03723](https://arxiv.org/abs/2606.03723) (abstract) | Merges LoRAs for different tasks into one rank-r LoRA, working in the space of the stacked factors | Same linear algebra on stacked factors. There the LoRAs are parallel tasks; here they are successive steps of one run |
| **COLA**, Xia et al., [2401.04151](https://arxiv.org/abs/2401.04151); **ReLoRA**, Lialin et al., [2307.05695](https://arxiv.org/abs/2307.05695) (abstracts) | Merge and restart LoRA during fine-tuning or pretraining | They motivate the chain by its higher total rank. We found no study of cutting that rank again for serving |
| **LoRA vs Full Fine-tuning**, Shuttleworth et al., [2410.21228](https://arxiv.org/abs/2410.21228) (abstract) | Compares the spectra of LoRA and full fine-tuning | About structure and forgetting, not about compressing the update |

Truncated SVD being the best low-rank approximation is the Eckart-Young theorem. Computing it from factors by QR is textbook
material. Tools that extract or resize LoRA adapters by SVD exist. **None of the method in `compile` is new.**

## What we did not find

A measurement of how accuracy and weight error depend on the compiled rank *for chains with frozen, resampled factors*
(RAC-LoRA, Bernoulli-LoRA), or of how the chain length changes the rank needed. Experiment 4 is a first small measurement of
that. It is not evidence that the question has never been studied.

## Methods implemented

* LoRA: Hu et al., [2106.09685](https://arxiv.org/abs/2106.09685)
* COLA: Xia, Qin, Hazan, [2401.04151](https://arxiv.org/abs/2401.04151)
* RAC-LoRA: Malinovsky et al., [2410.08305](https://arxiv.org/abs/2410.08305), published at NeurIPS 2025 as
  "Toward the First Optimization Framework for Low-Rank Adaptation"
* Bernoulli-LoRA: Sokolov et al., [2508.03820](https://arxiv.org/abs/2508.03820)
* rsLoRA scaling: Kalajdzievski, [2312.03732](https://arxiv.org/abs/2312.03732). LoRA+ learning rates: Hayou, Ghosh, Yu,
  [2402.12354](https://arxiv.org/abs/2402.12354)

Other theory for low-rank training: a non-asymptotic rate for plain LoRA gradient descent (Mu and Klabjan,
[2512.18248](https://arxiv.org/abs/2512.18248)) and randomised subspace optimisation (Chen et al.,
[2502.07222](https://arxiv.org/abs/2502.07222)).
