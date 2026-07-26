from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

# ====================== 1. 配置模块：统一管理超参，集中修改 ======================
@dataclass
class GPTConfig:
    # 模型参数
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    vocab_size: int = None
    block_size: int = 256
    dropout: float = 0.3
    # 训练参数
    batch_size: int = 64
    max_iters: int = 500
    eval_interval: int = 300  # 评估间隔
    learning_rate: float = 3e-4
    eval_iters: int = 200  # Loss 评估的批次数量
    # 设备自动判定
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

# 固定随机种子保证实验可复现
torch.manual_seed(1337)

# ====================== 2. 数据处理工具模块 ======================
class CharTokenizer:
    """
    字符级分词器：编码 / 解码、词表构建封装
    """
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> List[int]:
        return [self.stoi[c] for c in s]

    def decode(self, idx_list: List[int]) -> str:
        return ''.join([self.itos[i] for i in idx_list])


class TextDataset:
    """数据集加载、划分、batch 采样封装"""
    def __init__(self, file_path: str, config: GPTConfig):
        self.config = config
        # 加载文本
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        # 初始化分词器
        self.tokenizer = CharTokenizer(text)
        self.data = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        # 划分训练 / 验证 9:1
        split_idx = int(0.9 * len(self.data))
        self.train_data = self.data[:split_idx]
        self.val_data = self.data[split_idx:]

    def get_batch(self, split: str):
        """采样一批数据，返回 x,y 并自动迁移到 GPU"""
        data = self.train_data if split == "train" else self.val_data
        bs = self.config.batch_size
        blk = self.config.block_size
        # 随机起始索引
        ix = torch.randint(0, len(data) - blk, (bs,))
        x = torch.stack([data[i:i + blk] for i in ix])
        y = torch.stack([data[i + 1:i + blk + 1] for i in ix])

        x, y = x.to(self.config.device), y.to(self.config.device)
        return x, y

# ====================== 3. Transformer Decoder 基础组件模块 ======================
class SingleHeadAttention(nn.Module):
    """单头因果自注意力"""
    def __init__(self, head_size: int, config: GPTConfig):
        super().__init__()
        self.config = config
        n_embd = config.n_embd
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 注册下三角因果掩码缓冲区
        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor):
        k = self.key(x)
        q = self.query(x)
        B, T, C = k.shape
        # 缩放点积注意力 64*256*256
        wei = q @ k.transpose(-2, -1) / (C ** 0.5)
        # 掩码屏蔽未来 token
        wei = wei.masked_fill(self.tril[:T, :T] == 0, -float("inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        # 64*256*64
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """多头注意力融合"""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        head_size = config.n_embd // config.n_head
        self.heads = nn.ModuleList([SingleHeadAttention(head_size, config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor):
        # 拼接所有头输出
        concat_out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(concat_out))
        return out


class FeedForward(nn.Module):
    """Decoder 前馈网络"""
    def __init__(self, config: GPTConfig):
        super().__init__()
        n_embd = config.n_embd
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(config.dropout)
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class TransformerBlock(nn.Module):
    """单层 Decoder Block：LN + 多头注意力 + LN + FFN，带残差"""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x: torch.Tensor):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# ====================== 4. GPT 主模型模块 ======================
class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        # 嵌入层
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_embedding = nn.Embedding(config.block_size, config.n_embd)
        # 堆叠多层 Transformer
        self.blocks = nn.Sequential(*[TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.n_embd)
        # 输出预测头
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape
        # token + 位置嵌入
        tok_emb = self.token_embedding(idx)
        pos_emb = self.pos_embedding(torch.arange(T, device=self.config.device))
        x = tok_emb + pos_emb
        # Transformer 前向
        x = self.blocks(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        """自回归文本生成"""
        for _ in range(max_new_tokens):
            # 截断上下文至 block_size 长度
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            # 只取最后一个 token 预测
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            # 多项式采样下一个 token
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx

# ====================== 5. 训练器模块：封装训练、评估逻辑 ======================
class Trainer:
    def __init__(self, model: MiniGPT, dataset: TextDataset, config: GPTConfig):
        self.model = model
        self.dataset = dataset
        self.config = config
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-3)

    @torch.no_grad()
    def estimate_loss(self):
        """评估训练 / 验证集平均损失"""
        out = {}
        self.model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(self.config.eval_iters)
            for k in range(self.config.eval_iters):
                X, Y = self.dataset.get_batch(split)
                _, loss = self.model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        self.model.train()
        return out

    def train(self):
        """完整训练循环"""
        cfg = self.config
        print(f"Start training on {cfg.device}, total iterations: {cfg.max_iters}")
        for iter_step in range(cfg.max_iters):
            # 间隔评估损失
            if iter_step % cfg.eval_interval == 0:
                losses = self.estimate_loss()
                print(f"step {iter_step:5d} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}")
            # 训练单步
            xb, yb = self.dataset.get_batch("train")
            _, loss = self.model(xb, yb)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        print("Training finished!")

# ====================== 6. 程序入口模块（解耦，可单独调用训练 / 推理） ======================
def main():
    # 1. 初始化配置
    cfg = GPTConfig()
    # 2. 加载数据集
    try:
        dataset = TextDataset(file_path="../data/input.txt", config=cfg)
    except FileNotFoundError:
        print("错误：未找到 input.txt 文件，请放置文本文件到同目录！")
        return
    # 更新词表尺寸到配置
    cfg.vocab_size = dataset.tokenizer.vocab_size
    print(f"词表大小: {cfg.vocab_size}")
    # 3. 初始化模型并迁移设备
    model = MiniGPT(cfg).to(cfg.device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")
    # 4. 训练
    trainer = Trainer(model, dataset, cfg)
    trainer.train()
    # 5. 推理生成文本
    print("\n===== 生成文本 =====")
    start_ctx = torch.zeros((2, 1), dtype=torch.long, device=cfg.device)
    gen_idx = model.generate(start_ctx, max_new_tokens=1000)
    print(dataset.tokenizer.decode(gen_idx[0].tolist()))
    print('=================================================================')
    print(dataset.tokenizer.decode(gen_idx[1].tolist()))

if __name__ == "__main__":
    main()