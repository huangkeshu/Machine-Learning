
import torch
import torch.nn as nn
import math
import torch.nn.functional as F

# 点积缩放
class ScaledDotProductAttention(nn.Module):
    """
    公式：Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
    """
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q, k, v, mask = None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k) 
        if mask is not None :
            scores = scores.masked_fill(mask,-1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, v)
        return output, attn_weights
# 多头注意力机制
class MultiHeadAttention(nn.Module):
    """
    论文3.2.2节：多头注意力机制
    公式：MultiHead(Q,K,V) = Concat(head_1,...,head_h) W^O
    """
    def __init__(self, d_model = 512, num_heads = 8, dropout = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        # 线性投射层
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        assert d_model % num_heads == 0, f"d_model({d_model}) 必须能被 num_heads({num_heads}) 整除"
    
    def forward(self, q, k, v, mask = None):
        batch_size = q.size(0)
        q = self.w_q(q)
        k = self.w_k(k)
        v = self.w_v(v)

        q = q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.d_v).transpose(1, 2)

        output, attn_weights = self.attention(q, k, v, mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.w_o(output)
        output = self.dropout(output)
        return output, attn_weights
# 前馈神经网络
class FeedForward(nn.Module):
    """
    论文3.3节：逐位置前馈网络
    公式：FFN(x) = max(0, xW1 + b1) W2 + b2
    """
    def __init__(self, d_model = 512, d_ff = 2048, dropout = 0.1): 
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu
    
    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class PositionalEncoding(nn.Module):
    """
    论文3.5节：位置编码
    公式：PE(pos,2i) = sin(pos / (10000^(2i/d_model)))
    PE(pos,2i+1) = cos(pos / (10000^(2i/d_model)))
    """
    def __init__(self, d_model = 512, max_len = 5000, dropout = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :].detach()
        return self.dropout(x)

class EncoderLayer(nn.Module):
    """
    论文3.1节：单个编码器层
    包含两个子层：多头自注意力层 + 逐位置前馈网络
    每个子层都有残差连接 + 层归一化
    """
    def __init__(self, d_model = 512, num_heads = 8, d_ff = 2048, dropout = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask = None):
        """
        前向传播
        :param x: 输入张量，shape: [batch_size, seq_len, d_model]
        :param mask: 自注意力掩码，padding mask
        :return: 编码器层输出
        """

        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, mask)
        x = self.dropout(x)
        x = x + residual
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = x + residual
        return x

class DecoderLayer(nn.Module):
    """
    论文3.2.3节：单个解码器层
    包含三个子层：多头自注意力层 + 多头注意力层 + 逐位置前馈网络
    每个子层都有残差连接 + 层归一化
    """
    def __init__(self, d_model = 512, num_heads = 8, d_ff = 2048, dropout = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, look_ahead_mask, padding_mask = None):  # 前者不准往前看掩码，后者是填充掩码，序列不够长用的
        """
        前向传播
        :param x: 输入张量，shape: [batch_size, seq_len, d_model]
        :param encoder_output: 编码器输出，shape: [batch_size, seq_len, d_model]
        :param src_mask: 源语言掩码，padding mask
        :param tgt_mask: 目标语言掩码，padding mask
        :return: 解码器层输出
        """
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, look_ahead_mask)
        x = self.dropout(x)
        x = x + residual
        residual = x
        x = self.norm2(x)
        x, _ = self.cross_attn(x, encoder_output, encoder_output, padding_mask)
        x = self.dropout(x)
        x = x + residual
        residual = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = x + residual
        return x

class Encoder(nn.Module):
    """
    论文3.1节：编码器
    包含多个编码器层
    """
    def __init__(self, src_vocab_size, num_layers = 6, d_model = 512, num_heads = 8, d_ff = 2048, dropout = 0.1, max_seq_len = 5000):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(src_vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x, mask = None):
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        return x

class Decoder(nn.Module):
    """
    论文3.2节：解码器
    包含多个解码器层
    """
    def __init__(self, tgt_vocab_size, num_layers = 6, d_model = 512, num_heads = 8, d_ff = 2048, dropout = 0.1, max_seq_len = 5000):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x, encoder_output, look_ahead_mask, padding_mask = None):
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, encoder_output, look_ahead_mask, padding_mask)
        x = self.norm(x)
        return x

class Transformer(nn.Module):
    """
    论文1.2节：Transformer模型
    包含编码器 + 解码器
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, num_layers = 6, d_model = 512, num_heads = 8, d_ff = 2048, dropout = 0.1, max_seq_len = 5000, pad_token_id = 0):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.encoder = Encoder(src_vocab_size, num_layers, d_model, num_heads, d_ff, dropout, max_seq_len)
        self.decoder = Decoder(tgt_vocab_size, num_layers, d_model, num_heads, d_ff, dropout, max_seq_len)
        self.fc = nn.Linear(d_model, tgt_vocab_size)
        self._init_parameters()
    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    def create_padding_mask(self, seq):
        mask = (seq == self.pad_token_id).unsqueeze(1).unsqueeze(2)
        return mask
    def create_look_ahead_mask(self, seq_len):
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        mask = mask.unsqueeze(0).unsqueeze(0)
        return mask
    def forward(self, src_seq: torch.Tensor, tgt_seq: torch.Tensor):
        enc_padding_mask = self.create_padding_mask(src_seq)
        enc_output = self.encoder(src_seq, enc_padding_mask)
        tgt_seq_len = tgt_seq.size(1)
        look_ahead_mask = self.create_look_ahead_mask(tgt_seq_len).to(tgt_seq.device)
        tgt_padding_mask = self.create_padding_mask(tgt_seq)
        dec_self_attn_mask = torch.max(look_ahead_mask, tgt_padding_mask)
        dec_cross_attn_mask = self.create_padding_mask(src_seq)
        dec_output = self.decoder(tgt_seq, enc_output, dec_self_attn_mask, dec_cross_attn_mask)
        output = self.fc(dec_output)
        return output


