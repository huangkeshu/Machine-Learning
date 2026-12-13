import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
import dataset as D
from transformerV2 import Transformer

dev = "cuda" if torch.cuda.is_available() else "cpu"
ds, en_vocab, de_vocab = D.build_all()
loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=0,
                    collate_fn=D.collate_fn, drop_last=True)

model = Transformer(len(en_vocab), len(de_vocab), num_layers=3, d_model=256,
                    num_heads=8, d_ff=1024, dropout=0.1,
                    max_seq_len=64, pad_token_id=0).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9)

for step, (src, tgt) in enumerate(loader):
    src, tgt = src.to(dev), tgt.to(dev)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]          # ← 错位在这一行

    logits = model(src, tgt_in)                        # [B, T, V]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           tgt_out.reshape(-1), ignore_index=D.PAD_ID)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    print(step, loss.item())