import argparse
import ast
import json
import random
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

SID_RE = re.compile(r"<[^>]+>")


def clean_sid(x):
    return str(x).strip().strip('"').strip("'")


def parse_list(x):
    if isinstance(x, list):
        return x
    return ast.literal_eval(str(x))


def encode_text(tokenizer, text, bos=False, eos=False):
    ids = tokenizer.encode(text, add_special_tokens=False)

    if bos and tokenizer.bos_token_id is not None:
        ids = [tokenizer.bos_token_id] + ids

    if eos and tokenizer.eos_token_id is not None:
        ids = ids + [tokenizer.eos_token_id]

    return ids


def one_token_id(tokenizer, token):
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"SID token cannot be encoded as one token: {token}, ids={ids}")
    return ids[0]


class HardNegativeDataset(Dataset):
    def __init__(
        self,
        train_csv,
        hard_negative_jsonl,
        tokenizer,
        max_len=512,
        max_records=-1,
        seed=42,
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len

        df = pd.read_csv(train_csv)

        hard_records = {}
        with open(hard_negative_jsonl, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                hard_records[int(record["row_id"])] = record

        all_ids = list(range(len(df)))

        if max_records > 0 and max_records < len(all_ids):
            hard_ids = [i for i in all_ids if i in hard_records]
            normal_ids = [i for i in all_ids if i not in hard_records]

            rng = random.Random(seed)
            rng.shuffle(hard_ids)
            rng.shuffle(normal_ids)

            n_hard = min(len(hard_ids), max_records // 2)
            n_normal = min(len(normal_ids), max_records - n_hard)

            row_ids = hard_ids[:n_hard] + normal_ids[:n_normal]

            if len(row_ids) < max_records:
                remaining = [
                    i for i in all_ids
                    if i not in set(row_ids)
                ]
                row_ids += remaining[:max_records - len(row_ids)]

            rng.shuffle(row_ids)
        else:
            row_ids = all_ids

        self.features = []
        self.margin_count = 0
        self.truncated_count = 0

        for row_id in row_ids:
            row = df.iloc[row_id]
            hard = hard_records.get(row_id)

            history = [
                clean_sid(x)
                for x in parse_list(row["history_item_sid"])
            ]
            target_sid = clean_sid(row["item_sid"])

            instruction = (
                "Below is an instruction that describes a task, paired with an "
                "input that provides further context. Write a response that "
                "appropriately completes the request.\n"
                "### Instruction:\n"
                "Can you predict the next possible item that the user may expect?\n"
            )

            user_input = (
                "The user has interacted with items "
                + ", ".join(history)
                + " in chronological order. Can you predict the next possible "
                  "item that the user may expect?"
            )

            prompt = (
                "### User Input:\n"
                + user_input
                + "\n### Response:\n"
            )

            prompt_ids = encode_text(
                tokenizer,
                instruction + prompt,
                bos=True,
                eos=False,
            )

            target_parts = SID_RE.findall(target_sid)
            if "".join(target_parts) != target_sid:
                raise ValueError(f"Invalid target SID: {target_sid}")

            target_sid_ids = [
                one_token_id(tokenizer, token)
                for token in target_parts
            ]

            target_ids = encode_text(
                tokenizer,
                target_sid + "\n",
                bos=False,
                eos=True,
            )

            if target_ids[:len(target_sid_ids)] != target_sid_ids:
                raise ValueError(
                    f"Target SID tokenization mismatch: {target_sid}"
                )

            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids

            margin_position = 0
            positive_token_id = 0
            negative_token_id = 0
            margin_valid = 0

            if hard is not None:
                if clean_sid(hard["target_sid"]) != target_sid:
                    raise ValueError(
                        f"Target mismatch at row {row_id}: "
                        f"{target_sid} vs {hard['target_sid']}"
                    )

                negative_sid = clean_sid(hard["negative_sid"])
                negative_parts = SID_RE.findall(negative_sid)
                first = int(hard["first_divergence"])

                if (
                    first >= len(target_parts)
                    or first >= len(negative_parts)
                    or target_parts[:first] != negative_parts[:first]
                    or target_parts[first] == negative_parts[first]
                ):
                    raise ValueError(
                        f"Invalid hard negative at row {row_id}"
                    )

                positive_token_id = one_token_id(
                    tokenizer, target_parts[first]
                )
                negative_token_id = one_token_id(
                    tokenizer, negative_parts[first]
                )

                # Logits at this position predict the first-divergent token.
                margin_position = len(prompt_ids) + first - 1
                margin_valid = 1
                self.margin_count += 1

            offset = max(0, len(input_ids) - max_len)

            if offset > 0:
                self.truncated_count += 1
                input_ids = input_ids[offset:]
                labels = labels[offset:]
                margin_position -= offset

                if margin_position < 0:
                    margin_valid = 0

            self.features.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                    "margin_position": margin_position,
                    "positive_token_id": positive_token_id,
                    "negative_token_id": negative_token_id,
                    "margin_valid": margin_valid,
                }
            )

        print(f"dataset examples: {len(self.features)}")
        print(f"margin examples: {self.margin_count}")
        print(f"truncated examples: {self.truncated_count}")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


class PaddingCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(len(x["input_ids"]) for x in features)

        input_ids = []
        attention_mask = []
        labels = []

        for x in features:
            pad_len = max_len - len(x["input_ids"])

            input_ids.append(
                x["input_ids"] + [self.pad_token_id] * pad_len
            )
            attention_mask.append(
                x["attention_mask"] + [0] * pad_len
            )
            labels.append(
                x["labels"] + [-100] * pad_len
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "margin_position": torch.tensor(
                [x["margin_position"] for x in features],
                dtype=torch.long,
            ),
            "positive_token_id": torch.tensor(
                [x["positive_token_id"] for x in features],
                dtype=torch.long,
            ),
            "negative_token_id": torch.tensor(
                [x["negative_token_id"] for x in features],
                dtype=torch.long,
            ),
            "margin_valid": torch.tensor(
                [x["margin_valid"] for x in features],
                dtype=torch.bool,
            ),
        }


class MarginTrainer(Trainer):
    def __init__(
        self,
        *args,
        margin=1.0,
        margin_lambda=0.1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.margin = margin
        self.margin_lambda = margin_lambda
        self.last_print_step = -1

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        margin_position = inputs.pop("margin_position")
        positive_token_id = inputs.pop("positive_token_id")
        negative_token_id = inputs.pop("negative_token_id")
        margin_valid = inputs.pop("margin_valid")

        outputs = model(**inputs)
        ce_loss = outputs.loss
        logits = outputs.logits

        valid = margin_valid.bool()

        if valid.any():
            rows = torch.arange(
                logits.size(0),
                device=logits.device,
            )[valid]

            selected_logits = logits[
                rows,
                margin_position[valid],
            ]

            positive_logits = selected_logits.gather(
                1,
                positive_token_id[valid].unsqueeze(1),
            ).squeeze(1)

            negative_logits = selected_logits.gather(
                1,
                negative_token_id[valid].unsqueeze(1),
            ).squeeze(1)

            margin_loss = F.relu(
                self.margin - positive_logits + negative_logits
            ).mean()

            active_rate = (
                (self.margin - positive_logits + negative_logits > 0)
                .float()
                .mean()
                .item()
            )
        else:
            margin_loss = ce_loss.new_zeros(())
            active_rate = 0.0

        total_loss = ce_loss + self.margin_lambda * margin_loss

        step = int(self.state.global_step)
        if step % 20 == 0 and step != self.last_print_step:
            print(
                f"step={step} "
                f"ce={ce_loss.detach().float().item():.6f} "
                f"margin={margin_loss.detach().float().item():.6f} "
                f"active={active_rate:.4f}",
                flush=True,
            )
            self.last_print_step = step

        if return_outputs:
            return total_loss, outputs

        return total_loss


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--base_model", required=True)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--hard_negative_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--max_records", type=int, default=-1)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
    )
    parser.add_argument("--num_train_epochs", type=float, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--margin_lambda", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    dataset = HardNegativeDataset(
        train_csv=args.train_csv,
        hard_negative_jsonl=args.hard_negative_jsonl,
        tokenizer=tokenizer,
        max_len=args.max_len,
        max_records=args.max_records,
        seed=args.seed,
    )

    training_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        bf16=True,
        optim="adamw_torch",
        remove_unused_columns=False,
        report_to=[],
        dataloader_num_workers=0,
        seed=args.seed,
    )

    try:
        training_args = TrainingArguments(
            eval_strategy="no",
            **training_kwargs,
        )
    except TypeError:
        training_args = TrainingArguments(
            evaluation_strategy="no",
            **training_kwargs,
        )

    trainer = MarginTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=PaddingCollator(tokenizer.pad_token_id),
        margin=args.margin,
        margin_lambda=args.margin_lambda,
    )

    trainer.train()

    final_dir = Path(args.output_dir) / "final_checkpoint"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    with open(Path(args.output_dir) / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"saved to: {final_dir}")


if __name__ == "__main__":
    main()
