@torch.no_grad()
def greedy_decode(model, src_ids, de_vocab, device, max_len=50):
    """src_ids: 一句英文的 id 列表 -> 返回德文 id 列表（不含 BOS）"""
    model.eval()
    bos = de_vocab.token_to_index(de_vocab.bos_token)
    eos = de_vocab.token_to_index(de_vocab.eos_token)

    src = torch.tensor([src_ids], dtype=torch.long, device=device)    # [1, S]
    tgt = torch.full((1, 1), bos, dtype=torch.long, device=device)    # [1, 1] 只有 BOS

    for _ in range(max_len):
        logits  = model(src, tgt)                      # [1, T, 7882]
        next_id = logits[0, -1].argmax(dim=-1).item()  # 只要最后一个位置
        if next_id == eos:
            break
        tgt = torch.cat([tgt, torch.tensor([[next_id]], dtype=torch.long,
                                           device=device)], dim=1)

    return tgt[0, 1:].tolist()      # 去掉开头的 BOS