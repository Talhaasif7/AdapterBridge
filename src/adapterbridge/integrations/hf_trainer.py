"""Run a chain inside the Hugging Face Trainer (needs `transformers` and `accelerate`)."""

from pathlib import Path
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from adapterbridge.chain import Chain


class ChainCallback(TrainerCallback):
    """Drives `chain` and saves it: to '<checkpoint>/chain' with every checkpoint, to '<output_dir>/chain' at the end.

    To resume, pass the base model through `Chain.load(model, "<checkpoint>/chain")`, build the
    Trainer with that chain, and call `trainer.train(resume_from_checkpoint="<checkpoint>")`.
    """

    def __init__(self, chain: Chain):
        self.chain = chain

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if args.load_best_model_at_end:
            raise ValueError("load_best_model_at_end is not supported: its weights would disagree with the chain")
        if state.global_step != self.chain.total_steps:
            raise ValueError(
                f"the Trainer starts at step {state.global_step} but the chain is at step {self.chain.total_steps}; "
                "to resume, build the chain with Chain.load from the same checkpoint"
            )

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.chain.step(kwargs["optimizer"])

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if state.is_world_process_zero:
            self.chain.save(Path(str(args.output_dir)) / f"checkpoint-{state.global_step}" / "chain")

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.chain.finish()
        if state.is_world_process_zero:
            self.chain.save(Path(str(args.output_dir)) / "chain")
