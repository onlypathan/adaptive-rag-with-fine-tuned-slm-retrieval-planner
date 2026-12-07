"""QLoRA-train the 3B planner on the winning plans.

The model sees the same free prompt as prompted inference and learns to emit
the winning plan: strategy plus lexical and semantic queries. It does not
search and it does not call the answer model. Dev rows are scored only to
choose the epoch. A tie keeps the earlier epoch.

Train rows are the 14,101 training questions that have a winner. The 17
failures are skipped. Both-miss rows stay in the train set, labeled once.
The 1,200 dev rows and both test files stay out of the weight update.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ROOT_DIR
from src.planner.planner import planner_messages

PLANNER_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LABELS_PATH = ROOT_DIR / "results" / "labels" / "label15301.jsonl"
STATE_PATH = ROOT_DIR / "results" / "labels" / "label15301_state.json"
OUTPUT_DIR = ROOT_DIR / "results" / "planner" / "lora"
SMOKE_DIR = ROOT_DIR / "results" / "planner" / "lora-smoke"

EXPECTED_TRAIN = 14_084
EXPECTED_DEV = 1_200
SMOKE_TRAIN = 64
SMOKE_DEV = 16
RANK = 16
ALPHA = 32
DROPOUT = 0.05
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
EPOCHS = 2
BATCH_SIZE = 2
GRAD_ACCUM = 8
MAX_LENGTH = 2048
WARMUP_RATIO = 0.03
MAX_GRAD_NORM = 1.0
SEED = 42
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def load_index(path: Path) -> tuple[dict[str, dict], int]:
    """Last line for an id wins, matching the label job's resume rule."""
    index = {}
    duplicates = 0
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["id"] in index:
                duplicates += 1
            index[row["id"]] = row
    return index, duplicates


def target_text(plan: dict) -> str:
    """JSON the prompted model is asked to emit. The question field is added later."""
    payload = {
        "strategy": plan["strategy"],
        "queries": [
            {
                "lexical_query": query["lexical_query"],
                "semantic_query": query["semantic_query"],
            }
            for query in plan["queries"]
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def valid_plan(row: dict) -> str | None:
    """Return an error string when the saved winner cannot be a training target."""
    winner = row.get("winner")
    plan = row.get("label")
    if winner not in {"once", "split"} or not isinstance(plan, dict):
        return "missing winner"
    if plan.get("strategy") != winner:
        return "strategy does not match winner"
    queries = plan.get("queries")
    if not isinstance(queries, list) or not queries:
        return "queries missing"
    if winner == "once" and len(queries) != 1:
        return "once plan does not have one query"
    if winner == "split" and len(queries) < 2:
        return "split plan has fewer than two queries"
    for query in queries:
        if not isinstance(query, dict):
            return "query is not an object"
        if not query.get("lexical_query") or not query.get("semantic_query"):
            return "empty query field"
    return None


def both_missed(row: dict) -> bool:
    once_hits = row.get("once", {}).get("evidence", {}).get("hits")
    split_hits = row.get("split", {}).get("evidence", {}).get("hits")
    return once_hits == 0 and split_hits == 0


def build_splits(index: dict[str, dict]) -> tuple[list[dict], list[dict], dict]:
    """Keep a winner's plan. Failures are excluded. Dev is not training data."""
    train, dev = [], []
    invalid = []
    failed = 0
    kept_both_miss = {"train": 0, "dev": 0}
    for row in index.values():
        role = row.get("role")
        if role not in {"train", "dev"}:
            invalid.append(row.get("id"))
            continue
        if row.get("winner") not in {"once", "split"}:
            failed += 1
            continue
        problem = valid_plan(row)
        if problem is not None:
            invalid.append(row.get("id"))
            continue
        example = {
            "id": row["id"],
            "role": role,
            "dataset": row["dataset"],
            "question": row["question"],
            "winner": row["winner"],
            "target": target_text(row["label"]),
            "both_miss": both_missed(row),
        }
        if example["both_miss"]:
            kept_both_miss[role] += 1
        if role == "train":
            train.append(example)
        else:
            dev.append(example)
    if invalid:
        raise SystemExit(f"{len(invalid)} label rows are not usable. First id: {invalid[0]}")
    train.sort(key=lambda example: example["id"])
    dev.sort(key=lambda example: example["id"])
    summary = {
        "train": len(train),
        "dev": len(dev),
        "failed_excluded": failed,
        "both_miss_kept": kept_both_miss,
        "train_once": sum(example["winner"] == "once" for example in train),
        "train_split": sum(example["winner"] == "split" for example in train),
        "dev_once": sum(example["winner"] == "once" for example in dev),
        "dev_split": sum(example["winner"] == "split" for example in dev),
    }
    return train, dev, summary


def assert_shared_prompt() -> None:
    """The training prompt and the prompted planner have to stay the same text."""
    messages = planner_messages("EXAMPLE QUESTION")
    if [message["role"] for message in messages] != ["system", "user"]:
        raise SystemExit("planner_messages no longer returns system then user.")
    user = messages[1]["content"]
    required = [
        "EXAMPLE QUESTION",
        "at least two query dicts",
        'Never return strategy "split" with only one query.',
        "exactly one query dict",
    ]
    missing = [phrase for phrase in required if phrase not in user]
    if missing:
        raise SystemExit("The shared planner prompt is missing: " + "; ".join(missing))


def prepare() -> tuple[list[dict], list[dict], dict]:
    if not LABELS_PATH.exists() or not STATE_PATH.exists():
        raise SystemExit(f"Missing {LABELS_PATH} or {STATE_PATH}. Copy them from Discovery first.")
    state = json.loads(STATE_PATH.read_text())
    if not state.get("finished"):
        raise SystemExit("The label state is not finished. Refusing to train on a partial file.")
    index, duplicates = load_index(LABELS_PATH)
    if len(index) != state.get("settled"):
        raise SystemExit(
            f"Label file has {len(index)} ids; the state file says {state.get('settled')} settled."
        )
    assert_shared_prompt()
    train, dev, summary = build_splits(index)
    summary["duplicate_lines"] = duplicates
    summary["planner"] = PLANNER_MODEL
    if summary["train"] != EXPECTED_TRAIN or summary["dev"] != EXPECTED_DEV:
        raise SystemExit(
            f"Expected {EXPECTED_TRAIN} train and {EXPECTED_DEV} dev winners, "
            f"got {summary['train']} and {summary['dev']}."
        )
    return train, dev, summary


def print_summary(summary: dict) -> None:
    print(
        f"train {summary['train']} (once {summary['train_once']}, split {summary['train_split']})"
        f" | dev {summary['dev']} (once {summary['dev_once']}, split {summary['dev_split']})",
        flush=True,
    )
    print(
        f"failed excluded {summary['failed_excluded']}"
        f" | both-miss kept train {summary['both_miss_kept']['train']}"
        f" dev {summary['both_miss_kept']['dev']}"
        f" | duplicate lines {summary['duplicate_lines']}",
        flush=True,
    )


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_examples(examples: list[dict], tokenizer, max_length: int) -> list[dict]:
    """Mask the prompt. Loss is only on the target JSON, including its end token."""
    encoded = []
    too_long = []
    for example in examples:
        messages = planner_messages(example["question"])
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": example["target"]}],
            tokenize=False,
            add_generation_prompt=False,
        )
        if not full.startswith(prompt):
            raise SystemExit(f"Chat template is not a prefix for {example['id']}.")
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise SystemExit(f"Prompt tokens are not a prefix for {example['id']}.")
        if len(full_ids) > max_length:
            too_long.append(example["id"])
            continue
        encoded.append({
            "id": example["id"],
            "input_ids": full_ids,
            "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):],
        })
    if too_long:
        raise SystemExit(
            f"{len(too_long)} examples exceed {max_length} tokens. First id: {too_long[0]}"
        )
    return encoded


def collate(batch: list[dict], pad_id: int) -> dict:
    import torch

    width = max(len(row["input_ids"]) for row in batch)
    input_ids = []
    labels = []
    attention = []
    for row in batch:
        pad = width - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_id] * pad)
        labels.append(row["labels"] + [-100] * pad)
        attention.append([1] * len(row["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def run_epoch(model, rows: list[dict], tokenizer, optimizer, scheduler, batch_size: int, train: bool) -> float:
    import torch

    order = list(rows)
    if train:
        random.shuffle(order)
    total_loss = 0.0
    total_tokens = 0
    model.train(train)
    step_loss = 0.0
    step_tokens = 0
    microsteps = 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(order), batch_size):
        batch = collate(order[start:start + batch_size], tokenizer.pad_token_id)
        batch = {key: value.to(model.device) for key, value in batch.items()}
        n_tokens = int((batch["labels"] != -100).sum().item())
        with torch.set_grad_enabled(train):
            loss = model(**batch).loss
        total_loss += float(loss.detach().item()) * n_tokens
        total_tokens += n_tokens
        if not train:
            continue
        (loss / GRAD_ACCUM).backward()
        step_loss += float(loss.detach().item()) * n_tokens
        step_tokens += n_tokens
        microsteps += 1
        reached_end = start + batch_size >= len(order)
        if microsteps == GRAD_ACCUM or reached_end:
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            done = min(start + batch_size, len(order))
            if done % (batch_size * GRAD_ACCUM * 10) < batch_size or reached_end:
                mean = step_loss / step_tokens if step_tokens else 0.0
                print(f"train {done}/{len(order)} loss {mean:.4f}", flush=True)
            step_loss = 0.0
            step_tokens = 0
            microsteps = 0
    if total_tokens == 0:
        raise SystemExit("An epoch had no target tokens.")
    return total_loss / total_tokens


def load_student():
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(PLANNER_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        PLANNER_MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=RANK,
        lora_alpha=ALPHA,
        lora_dropout=DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    ))
    model.print_trainable_parameters()
    return model, tokenizer


def save_adapter(model, tokenizer, directory: Path, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    (directory / "run.json").write_text(json.dumps(payload, indent=2) + "\n")


def budget_seconds() -> float | None:
    raw = os.environ.get("TRAIN_BUDGET_SECONDS")
    if not raw:
        return None
    return float(raw)


def train(train_rows: list[dict], dev_rows: list[dict], summary: dict, smoke: bool) -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA needs the Discovery GPU. Refusing to train on CPU.")
    epochs = 1 if smoke else EPOCHS
    output_dir = SMOKE_DIR if smoke else OUTPUT_DIR
    if not smoke and (output_dir / "best" / "adapter_config.json").exists():
        raise SystemExit(f"{output_dir / 'best'} already exists. Refusing to overwrite a finished adapter.")
    set_seed(SEED)
    print(f"loading {PLANNER_MODEL}", flush=True)
    started = time.perf_counter()
    model, tokenizer = load_student()
    print("encoding prompts", flush=True)
    train_encoded = encode_examples(train_rows, tokenizer, MAX_LENGTH)
    dev_encoded = encode_examples(dev_rows, tokenizer, MAX_LENGTH)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    updates_per_epoch = max(1, -(-len(train_encoded) // (BATCH_SIZE * GRAD_ACCUM)))
    total_updates = updates_per_epoch * epochs
    warmup_updates = max(1, int(total_updates * WARMUP_RATIO))

    def learning_rate(update: int) -> float:
        if update < warmup_updates:
            return (update + 1) / warmup_updates
        remain = total_updates - warmup_updates
        if remain <= 1:
            return 1.0
        return max(0.0, (total_updates - update) / remain)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate)
    best_loss = float("inf")
    best_epoch = None
    history = []
    limit = budget_seconds()
    for epoch in range(1, epochs + 1):
        elapsed = time.perf_counter() - started
        if limit is not None and elapsed >= limit:
            print(f"stopping before epoch {epoch}: budget reached", flush=True)
            break
        set_seed(SEED + epoch)
        print(f"epoch {epoch}/{epochs}", flush=True)
        train_loss = run_epoch(model, train_encoded, tokenizer, optimizer, scheduler, BATCH_SIZE, True)
        dev_loss = run_epoch(model, dev_encoded, tokenizer, optimizer, scheduler, BATCH_SIZE, False)
        record = {"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss}
        history.append(record)
        print(
            f"epoch {epoch} train loss {train_loss:.4f} dev loss {dev_loss:.4f}",
            flush=True,
        )
        payload = {**summary, **record, "history": history, "smoke": smoke}
        save_adapter(model, tokenizer, output_dir / f"epoch-{epoch}", payload)
        if dev_loss < best_loss:
            best_loss = dev_loss
            best_epoch = epoch
            save_adapter(model, tokenizer, output_dir / "best", payload)
    if best_epoch is None:
        raise SystemExit("No epoch finished.")
    finished = len(history) == epochs
    state = {
        "planner": PLANNER_MODEL,
        "smoke": smoke,
        "finished": finished,
        "best_epoch": best_epoch,
        "best_dev_loss": best_loss,
        "history": history,
        "train": summary["train"],
        "dev": summary["dev"],
        "rank": RANK,
        "alpha": ALPHA,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "epochs_requested": epochs,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "max_length": MAX_LENGTH,
        "seed": SEED,
        "target_modules": TARGET_MODULES,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(
        f"best epoch {best_epoch} dev loss {best_loss:.4f} saved to {output_dir / 'best'}",
        flush=True,
    )
    print("TRAIN_COMPLETE" if finished else "TRAIN_STOPPED_EARLY", flush=True)


def main() -> None:
    smoke = "--smoke" in sys.argv
    prepare_only = "--prepare-only" in sys.argv
    if os.environ.get("SLURM_JOB_ID") is None and "--allow-local" not in sys.argv and not prepare_only:
        raise SystemExit("Refusing to train outside a Slurm job. Use --prepare-only to check the rows.")
    train_rows, dev_rows, summary = prepare()
    print_summary(summary)
    if prepare_only:
        print("PREPARE_OK", flush=True)
        return
    if smoke:
        random.seed(SEED)
        random.shuffle(train_rows)
        random.shuffle(dev_rows)
        train_rows = train_rows[:SMOKE_TRAIN]
        dev_rows = dev_rows[:SMOKE_DEV]
        summary = {
            **summary,
            "train": len(train_rows),
            "dev": len(dev_rows),
            "train_once": sum(row["winner"] == "once" for row in train_rows),
            "train_split": sum(row["winner"] == "split" for row in train_rows),
            "dev_once": sum(row["winner"] == "once" for row in dev_rows),
            "dev_split": sum(row["winner"] == "split" for row in dev_rows),
            "both_miss_kept": {
                "train": sum(row["both_miss"] for row in train_rows),
                "dev": sum(row["both_miss"] for row in dev_rows),
            },
            "smoke": True,
        }
        print(f"smoke subset train {len(train_rows)} dev {len(dev_rows)}", flush=True)
    train(train_rows, dev_rows, summary, smoke)


if __name__ == "__main__":
    main()
