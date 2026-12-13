
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import dataset as D
from transformerV2 import Transformer

BATCH, EPOCHS = 128, 10
D_MODEL, NLAYER, NHEAD, DFF = 256, 3, 8, 1024
WARMUP, CLIP, LR_BASE = 400, 1.0, 1.0
SEED = 42
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def noam(step):
    step = max(step, 1)
    return (D_MODEL ** -0.5) * min(step ** -0.5, step * WARMUP ** -1.5)


def build_splits(min_freq=2):
    en_vocab = D.build_vocabulary(rf"{D.DATA_DIR}\train.en", min_freq)
    de_vocab = D.build_vocabulary(rf"{D.DATA_DIR}\train.de", min_freq)

    def mk(name):
        return D.PairDataset(D.read_lines(rf"{D.DATA_DIR}\{name}.en"),
                             D.read_lines(rf"{D.DATA_DIR}\{name}.de"),
                             en_vocab, de_vocab)
    return mk("train"), mk("val"), mk("test2016"), en_vocab, de_vocab


@torch.no_grad()
def run_loss(model, loader):
    model.eval()
    tot, n = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(DEV), tgt.to(DEV)
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               tgt[:, 1:].reshape(-1), ignore_index=D.PAD_ID,
                               reduction="sum")
        tot += loss.item()
        n += (tgt[:, 1:] != D.PAD_ID).sum().item()
    model.train()
    return tot / n


def main():
    torch.manual_seed(SEED)
    print("正在读取训练集...")
    tr_ds, va_ds, te_ds, en_vocab, de_vocab = build_splits()
    print(f"训练集样本数: {len(tr_ds)}")
    print("正在读取验证集...")
    print(f"验证集样本数: {len(va_ds)}")
    print("正在读取测试集...")
    print(f"测试集样本数: {len(te_ds)}")
    print("数据加载成功!")
    print(f"词表大小: en={len(en_vocab)} de={len(de_vocab)}")

    tr_l = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, num_workers=0,
                      collate_fn=D.collate_fn, drop_last=True)
    va_l = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=0,
                      collate_fn=D.collate_fn)
    te_l = DataLoader(te_ds, batch_size=256, shuffle=False, num_workers=0,
                      collate_fn=D.collate_fn)

    model = Transformer(len(en_vocab), len(de_vocab), num_layers=NLAYER, d_model=D_MODEL,
                        num_heads=NHEAD, d_ff=DFF, dropout=0.1,
                        max_seq_len=64, pad_token_id=0).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR_BASE, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, noam)

    log = []
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        run, n = 0.0, 0
        for src, tgt in tr_l:
            src, tgt = src.to(DEV), tgt.to(DEV)
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   tgt[:, 1:].reshape(-1), ignore_index=D.PAD_ID)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            sched.step()
            run += loss.item()
            n += 1
        tr = run / n
        va = run_loss(model, va_l)
        sec = int(time.time() - t0)
        print(f"Epoch: {ep:02d} | Time: {sec//60}m {sec%60}s")
        print(f"      Train Loss: {tr:.3f} | Val. Loss: {va:.3f}")
        log.append((ep, tr, va))

    te = run_loss(model, te_l)
    print(f"Test Loss: {te:.3f}")

    with open("loss_log.csv", "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss\n")
        for ep, tr, va in log:
            f.write(f"{ep},{tr:.6f},{va:.6f}\n")
    print("损失曲线已存: loss_log.csv")


if __name__ == "__main__":
    main()
