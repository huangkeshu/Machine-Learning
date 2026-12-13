"""Multi30k en->de 数据管道：词表 + Dataset + collate_fn

用法：
    python dataset.py          # 跑自检
    from dataset import build_vocabulary, PairDataset, collate_fn, tokenize
"""
import re
from collections import Counter, OrderedDict

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


PAD_ID = 0                     
DATA_DIR = r"F:\学习，真的\机器学习\邱锡鹏\机器学习作业\transformer\data\multi30k"


class Vocabulary:
    def __init__(self):
        self.token_to_idx = OrderedDict()
        self.idx_to_token = OrderedDict()
        self.num_tokens = 0

        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"

        for t in (self.pad_token, self.unk_token, self.bos_token, self.eos_token):
            self.add_token(t)                

    def add_token(self, token):
        if token not in self.token_to_idx:
            self.token_to_idx[token] = self.num_tokens
            self.idx_to_token[self.num_tokens] = token
            self.num_tokens += 1

    def add_tokens(self, tokens):
        for token in tokens:
            self.add_token(token)

    def token_to_index(self, token):

        return self.token_to_idx.get(token, self.token_to_idx[self.unk_token])

    def lookup_token(self, token):
        return self.token_to_index(token)

    def index_to_token(self, index):
        return self.idx_to_token.get(index, self.unk_token)

    def __len__(self):
        return self.num_tokens

    def __contains__(self, token):
        return token in self.token_to_idx



TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text, lower=True):
    if lower:
        text = text.lower()
    return TOKEN_RE.findall(text)


def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln for ln in (line.strip() for line in f) if ln]


def build_vocabulary(path, min_freq=2):
    counter = Counter()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            counter.update(tokenize(line))
    vocab = Vocabulary()
    for token, count in counter.most_common():
        if count >= min_freq:
            vocab.add_token(token)
    return vocab


def save_vocabulary(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(vocab)):
            f.write(vocab.index_to_token(i) + "\n")


def load_vocabulary(path):
    vocab = Vocabulary()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            token = line.rstrip("\n")
            if token:
                vocab.add_token(token)
    return vocab



def encode(line, vocab):
    return [vocab.token_to_index(t) for t in tokenize(line)]


class PairDataset(Dataset):
    def __init__(self, src_lines, tgt_lines, src_vocab, tgt_vocab):
        assert len(src_lines) == len(tgt_lines), \
            f"行数不相等: {len(src_lines)} vs {len(tgt_lines)}"
        assert src_vocab.token_to_index(src_vocab.pad_token) == PAD_ID, "src 词表的 pad 不是 0"
        assert tgt_vocab.token_to_index(tgt_vocab.pad_token) == PAD_ID, "tgt 词表的 pad 不是 0"
        self.src_lines = src_lines
        self.tgt_lines = tgt_lines
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.src_lines)

    def __getitem__(self, index):
        src = encode(self.src_lines[index], self.src_vocab)
        tgt = ([self.tgt_vocab.token_to_index(self.tgt_vocab.bos_token)]
               + encode(self.tgt_lines[index], self.tgt_vocab)
               + [self.tgt_vocab.token_to_index(self.tgt_vocab.eos_token)])
        return src, tgt


def collate_fn(batch):
    srcs, tgts = zip(*batch)
    src = pad_sequence([torch.tensor(s, dtype=torch.long) for s in srcs],
                       batch_first=True, padding_value=PAD_ID)
    tgt = pad_sequence([torch.tensor(t, dtype=torch.long) for t in tgts],
                       batch_first=True, padding_value=PAD_ID)
    return src, tgt



def build_all(min_freq=2):
    en_vocab = build_vocabulary(rf"{DATA_DIR}\train.en", min_freq)
    de_vocab = build_vocabulary(rf"{DATA_DIR}\train.de", min_freq)
    ds = PairDataset(read_lines(rf"{DATA_DIR}\train.en"),
                     read_lines(rf"{DATA_DIR}\train.de"),
                     en_vocab, de_vocab)
    return ds, en_vocab, de_vocab


if __name__ == "__main__":
    ds, en_vocab, de_vocab = build_all()
    print("en_vocab =", len(en_vocab), " de_vocab =", len(de_vocab))
    print("pad/unk/bos/eos =", [en_vocab.token_to_index(t) for t in
                                ("<pad>", "<unk>", "<bos>", "<eos>")])
    print("len(ds) =", len(ds))

    src, tgt = ds[0]
    print("\nds[0].src =", src)
    print("ds[0].tgt =", tgt)
    print("src 还原 :", " ".join(en_vocab.index_to_token(i) for i in src))
    print("tgt 还原 :", " ".join(de_vocab.index_to_token(i) for i in tgt))

    src_b, tgt_b = collate_fn([ds[i] for i in range(64)])
    print("\nbatch src:", tuple(src_b.shape), src_b.dtype)
    print("batch tgt:", tuple(tgt_b.shape), tgt_b.dtype)
    print("batch 里 pad 的比例: src %.1f%%  tgt %.1f%%" % (
        100 * (src_b == 0).float().mean(), 100 * (tgt_b == 0).float().mean()))

    # 错位检查
    tgt_in, tgt_out = tgt_b[:, :-1], tgt_b[:, 1:]
    print("\n错位检查 -> tgt_in 首列全 BOS:", bool((tgt_in[:, 0] == 2).all()))
    print("             tgt_out 含 EOS:", bool((tgt_out == 3).any()))

    # 存盘往返
    save_vocabulary(en_vocab, "vocab.en.txt")
    save_vocabulary(de_vocab, "vocab.de.txt")
    en2 = load_vocabulary("vocab.en.txt")
    print("\n存盘往返一致:", len(en2) == len(en_vocab) and
          all(en2.token_to_index(t) == en_vocab.token_to_index(t)
              for t in en_vocab.token_to_idx))
