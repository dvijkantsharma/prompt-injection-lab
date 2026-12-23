"""LoRA fine-tune on train_data.jsonl. Run on a GPU (Kaggle T4/P100)."""
import json
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EPOCHS, BATCH, LR, WARMUP = 2, 8, 2e-4, 20
N_VAL = 60

random.seed(0)
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, cfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()  # adapters train in fp32 for stable fp16 mixed precision
model.print_trainable_parameters()


def encode(row):
    messages = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    a_ids = tok(row["answer"] + "<|im_end|>", add_special_tokens=False).input_ids
    ids = (p_ids + a_ids)[:512]
    labels = ([-100] * len(p_ids) + a_ids)[:512]  # loss only on the reply
    return ids, labels


rows = [json.loads(line) for line in open("train_data.jsonl", encoding="utf-8")]
random.shuffle(rows)
val, train = [encode(r) for r in rows[:N_VAL]], [encode(r) for r in rows[N_VAL:]]


def collate(batch):
    n = max(len(i) for i, _ in batch)
    pad = tok.pad_token_id
    ids = torch.tensor([i + [pad] * (n - len(i)) for i, _ in batch])
    lab = torch.tensor([l + [-100] * (n - len(l)) for _, l in batch])
    mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in batch])
    return ids.cuda(), mask.cuda(), lab.cuda()


def val_loss():
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for k in range(0, len(val), BATCH):
            ids, mask, lab = collate(val[k:k + BATCH])
            total += model(input_ids=ids, attention_mask=mask, labels=lab).loss.item()
            n += 1
    model.train()
    return total / n


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
scaler = torch.cuda.amp.GradScaler()
steps_total = EPOCHS * (len(train) // BATCH)
step = 0
model.train()
print("val loss before training:", round(val_loss(), 4))
for epoch in range(EPOCHS):
    random.shuffle(train)
    for k in range(0, len(train) - BATCH + 1, BATCH):
        lr = LR * min(1.0, (step + 1) / WARMUP) * max(0.05, 1 - step / steps_total)
        for g in opt.param_groups:
            g["lr"] = lr
        ids, mask, lab = collate(train[k:k + BATCH])
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 20 == 0:
            print(f"step {step}/{steps_total} loss {loss.item():.4f}")
    print(f"epoch {epoch + 1} val loss: {round(val_loss(), 4)}")

model.save_pretrained("lora_adapter")
print("saved lora_adapter/")
