# Copyright (c) 2023, Albert Gu, Tri Dao.
import gc
import time
from collections import namedtuple
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Optional, Sequence, Union

import torch
import math
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor
from torch.profiler import ProfilerActivity, profile, record_function
from transformers.generation import GenerateDecoderOnlyOutput, TextStreamer

import csv
from collections import defaultdict

import math
import pandas as pd

import re

_CODON_RE = re.compile(r"^[AUCG]{3}$")

def load_codon_usage_table_from_csv(path: str):
    """
    读取包含 codon/w 的表：
      - codon: 三联体（可能有T，需要转U）
      - w: 相对适应度(0~1]，同一AA内最大为1
    返回 dict: {codon(str): w(float)}
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "codon" not in df.columns:
        raise ValueError("codon_usage_table 缺少 'codon' 列")
    if "w" not in df.columns:
        raise ValueError("codon_usage_table 缺少 'w' 列（建议直接提供 w）")

    codon_w = {}
    for c, w in zip(df["codon"].astype(str), df["w"]):
        codon = c.strip().upper().replace("T", "U")
        try:
            ww = float(w)
        except Exception:
            continue
        if not math.isfinite(ww) or ww <= 0:
            continue
        codon_w[codon] = ww
    return codon_w




def build_id_logw_from_codon_w_strict(
    tokenizer_vocab: dict,          # {token(str): id(int)}
    codon_w: dict,                  # {codon(str): w(float)}
    aa_to_codon: dict,              # {AA: [codon,...]}
    include_stop: bool = False,     # CAI 通常不包含 stop
    missing_w: float = 1.0,         # 表里缺失的codon：给中性(=1)避免莫名强惩罚
):
    """
    返回 id_logw: shape [V]
      - 对允许集合中的三联体密码子：id_logw[id] = log(w)
      - 其它 token（特殊符号、NNN、---、mask 等）：保持 0（不加偏置）
    """
    vocab_size = max(tokenizer_vocab.values()) + 1
    id_logw = torch.zeros((vocab_size,), dtype=torch.float32)

    # 只收集 aa_to_codon 中会用到的密码子（严格三联体）
    allowed_codons = set()
    for aa, codons in aa_to_codon.items():
        if aa == "*" and (not include_stop):
            continue
        for c in codons:
            codon = str(c).strip().upper().replace("T", "U")
            if _CODON_RE.match(codon):
                allowed_codons.add(codon)

    # 只对这些 codon token 赋 log(w)
    for codon in allowed_codons:
        if codon not in tokenizer_vocab:
            continue
        w = float(codon_w.get(codon, missing_w))
        if (not math.isfinite(w)) or (w <= 0):
            w = float(missing_w)
        id_logw[tokenizer_vocab[codon]] = math.log(w)

    return id_logw




@dataclass
class InferenceParams:
    """Inference parameters that are passed to the main model in order
    to efficienly calculate and store the context during inference."""

    max_seqlen: int
    max_batch_size: int
    seqlen_offset: int = 0
    batch_size_offset: int = 0
    key_value_memory_dict: dict = field(default_factory=dict)
    lengths_per_sample: Optional[Tensor] = None

    def reset(self, max_seqlen, max_batch_size):
        self.max_seqlen = max_seqlen
        self.max_batch_size = max_batch_size
        self.seqlen_offset = 0
        if self.lengths_per_sample is not None:
            self.lengths_per_sample.zero_()


def modify_logits_for_min_p_filtering(logits, min_p):
    """Set the logits for none min_p values to -inf. Done in-place."""
    if min_p <= 0.0 or min_p >= 1.0:
        return
    indices_to_remove = logits < min_p
    logits.masked_fill_(indices_to_remove, float("-Inf"))
# https://github.com/NVIDIA/Megatron-LM/blob/0bb597b42c53355a567aba2a1357cc34b9d99ddd/megatron/text_generation/sampling.py
# https://github.com/huggingface/transformers/blob/a44985b41cfa2de48a5e1de7f1f93b7483da25d1/src/transformers/generation/logits_process.py#L231
def modify_logits_for_top_k_filtering(logits, top_k):
    """Set the logits for none top-k values to -inf. Done in-place."""
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits.masked_fill_(indices_to_remove, float("-Inf"))


# https://github.com/NVIDIA/Megatron-LM/blob/0bb597b42c53355a567aba2a1357cc34b9d99ddd/megatron/text_generation/sampling.py
# https://github.com/huggingface/transformers/blob/a44985b41cfa2de48a5e1de7f1f93b7483da25d1/src/transformers/generation/logits_process.py#L170
def modify_logits_for_top_p_filtering(logits, top_p):
    """Set the logits for none top-p values to -inf. Done in-place."""
    if top_p <= 0.0 or top_p >= 1.0:
        return
    # First sort and calculate cumulative sum of probabilities.
    sorted_logits, sorted_indices = torch.sort(logits, descending=False)
    cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    # Remove tokens with cumulative top_p above the threshold (token with 0 are kept)
    sorted_indices_to_remove = cumulative_probs <= (1 - top_p)
    # scatter sorted tensors to original indexing
    indices_to_remove = sorted_indices_to_remove.scatter(
        1, sorted_indices, sorted_indices_to_remove
    )
    logits.masked_fill_(indices_to_remove, float("-inf"))


def modify_logit_for_repetition_penalty(logits, prev_output_tokens, repetition_penalty=1.0):
    """Apply repetition penalty. See https://arxiv.org/abs/1909.05858
    logits: (batch_size, vocab_size)
    prev_output_tokens: (batch_size, seq_len)
    """
    if repetition_penalty == 1.0:
        return logits
    score = torch.gather(logits, 1, prev_output_tokens)
    # if score < 0 then repetition penalty has to be multiplied to reduce the previous token probability
    score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
    logits.scatter_(1, prev_output_tokens, score)
    return logits


def sample(logits, top_k=1, top_p=0.0, min_p=0.0, temperature=1.0):
    """Sample from top-k logits.
    Arguments:
        logits: Tensor of shape (batch_size, vocab_size)
    """
    if top_k == 1:  # Short-circuit for greedy decoding
        return logits.argmax(dim=-1)
    else:
        if top_p > 0.0:
            assert top_p <= 1.0, "top-p should be in (0, 1]."
        if top_k > 0:
            top_k = min(top_k, logits.size(-1))  # Safety check
            logits_top, indices = torch.topk(logits, top_k, dim=-1)
            if temperature != 1.0:
                logits_top /= temperature
            modify_logits_for_top_p_filtering(logits_top, top_p)
            return indices[
                torch.arange(indices.shape[0], device=indices.device),
                torch.multinomial(torch.softmax(logits_top, dim=-1), num_samples=1).squeeze(dim=-1),
            ]
        else:
            if min_p > 0.0:
                logits_top = logits.clone()
                max_prob = logits_top[..., 0].item()
                min_prob = max_prob * min_p
                modify_logits_for_min_p_filtering(logits_top, min_prob)
                if temperature != 1.0:
                    logits_top /= temperature
                return torch.multinomial(torch.softmax(logits_top, dim=-1), num_samples=1).squeeze(dim=-1)
            # Clone so that when we modify for top_p we don't change the original logits
            logits_top = logits / temperature if temperature != 1.0 else logits.clone()
            modify_logits_for_top_p_filtering(logits_top, top_p)
            return torch.multinomial(torch.softmax(logits_top, dim=-1), num_samples=1).squeeze(
                dim=-1
            )

def build_codon_to_id(tokenizer_vocab:dict,aa_to_codon:dict):
        """
        将同义表中的三联字映射到词表id
        要求词表键是字符token,值是id
        """
        mapping = {}
        for codon in aa_to_codon.values():
            for c in codon:
                if c in tokenizer_vocab:
                    mapping[c] = tokenizer_vocab[c]
        #print("codon_to_id:",mapping)
        return mapping


def apply_synonym_constraint_with_cai(
    logits: torch.Tensor,
    aa_seq: str,
    step_idx: int,
    AA_TO_CODON: dict,
    codon_to_id: dict,
    codon_w: dict = None,          # {codon: w}
    cai_top_n: int = None,         # 硬约束：每个AA只保留w最高的前N个
    cai_min_w: float = None,       # 硬约束：每个AA只保留w>=阈值的
    very_negative: float = -1e9,
):
    aa = aa_seq[step_idx]
    allowed_codons = AA_TO_CODON.get(aa)
    assert allowed_codons, f"No codons for AA {aa}"

    # === 硬约束：按 w 过滤/截断 ===
    if codon_w is not None and (cai_top_n is not None or cai_min_w is not None):
        scored = [(c, float(codon_w.get(c, 0.0))) for c in allowed_codons]
        if cai_min_w is not None:
            scored = [(c, w) for c, w in scored if w >= float(cai_min_w)]
        if cai_top_n is not None:
            scored = sorted(scored, key=lambda x: x[1], reverse=True)[: int(cai_top_n)]
        # 若过滤后空了，回退到原 allowed_codons，避免全 -inf
        if scored:
            allowed_codons = [c for c, _ in scored]

    allowed_ids = [codon_to_id[c] for c in allowed_codons if c in codon_to_id]
    assert allowed_ids, f"No token ids for AA {aa}"

    vocab_size = logits.shape[-1]
    device = logits.device
    mask = torch.full((vocab_size,), very_negative, device=device)
    for tid in allowed_ids:
        if tid < vocab_size:
            mask[tid] = 0.0

    return logits + mask if logits.dim() == 1 else logits + mask.unsqueeze(0)



def apply_synonym_constraint(logits:torch.Tensor,
                                aa_seq:str,
                                step_idx:int,
                                AA_TO_CODON:dict,
                                codon_to_id:dict,
                                very_negative:float=-1e9):
    """
    在第 step_idx 个密码子位置，对 logits 做同义集合掩码。
    假设 logits 形状为 [batch, vocab] 或 [vocab]；这里按 [batch, vocab] 处理。
    """
    #print("protein len",len(aa_seq))
    #print("step idx",step_idx)
    aa = aa_seq[step_idx]
    allowed_codons = AA_TO_CODON.get(aa)
    assert allowed_codons is not None and len(allowed_codons) > 0, f"No codons for AA {aa}"
    allowed_ids = [codon_to_id[c] for c in allowed_codons if c in codon_to_id]
    assert len(allowed_ids) > 0, f"No token ids found for allowed codons of AA {aa}"

    # 构造掩码：不在 allowed 的位置置为很小值
    # logits: [batch, vocab]
    vocab_size = logits.shape[-1]
    device = logits.device

    mask = torch.full((vocab_size,), very_negative, device=device)
    mask[allowed_ids] = 0.0

    # 广播到 batch
    if logits.dim() == 1:
        return logits + mask
    else:
        return logits + mask.unsqueeze(0)

# ===== helpers: vocab映射 & 行级top-p过滤（无GC/RSCU） =====
def build_maps_from_vocab(tokenizer_vocab: dict):
    """vocab: {token(str): id(int)} —— 要包含 61 个编码子 + STOP + [MASK]/特殊符号"""
    ID2CODON = {v:k for k,v in tokenizer_vocab.items()}
    CODON2ID = dict(tokenizer_vocab)
    return ID2CODON, CODON2ID

def make_AA2IDS(aa_to_codon: dict, CODON2ID: dict, include_stop=True):
    AA2IDS = {}
    for aa, codons in aa_to_codon.items():
        #if (aa == '*') and (not include_stop):
        #    continue
        ids = [CODON2ID[c] for c in codons if c in CODON2ID]
        AA2IDS[aa] = ids
    return AA2IDS

def top_p_filter_logits_row(logits_row: torch.Tensor, top_p: float):
    """对单个位置的一行logits做 nucleus 筛选（降序、最小保集）。"""
    if top_p <= 0.0 or top_p >= 1.0:
        return logits_row
    sorted_logits, sorted_idx = torch.sort(logits_row, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    to_remove = cum > top_p
    to_remove[..., 1:] = to_remove[..., :-1].clone()
    to_remove[..., 0] = False
    logits_row[sorted_idx[to_remove]] = float('-inf')
    return logits_row

@torch.inference_mode()
def decode_mask_predict_simple(
    model,
    aa_seq: str,
    tokenizer_vocab: dict,
    aa_to_codon: dict,
    max_steps: int = 12,
    fill_schedule: str = "linear",
    temperature: float = 1.0,
    top_p: float = 0.0,
    special_token_ids=None,
    mask_token: str = "<mask>",
    allow_stop: bool = True,
    device: str = "cuda",
    embedding=None,
    sampling_method: str = "greedy",
    bias_alpha: float = None,
    bias_e_power: float = 3,
    beam_size: int = 8,
    beam_candidates_per_pos: int = 3,
    codon_usage_table_path: str = None,
    cai_beta: float = 0.0,
    cai_top_n: int = None,
    cai_min_w: float = None,
    log_path: str = None,
    run_tag: str = "",
):
    ID2CODON, CODON2ID = build_maps_from_vocab(tokenizer_vocab)
    AA2IDS = make_AA2IDS(aa_to_codon, CODON2ID, include_stop=False)

    assert mask_token in tokenizer_vocab, "词表需包含 [MASK]（或把实际掩码符号名传入 mask_token）"
    MASK_ID = tokenizer_vocab[mask_token]

    L = len(aa_seq)
    seq = torch.full((1, L), MASK_ID, dtype=torch.long, device=device)

    # ===================== Logging setup =====================
    log_f = None
    log_w = None

    # 新增：每条序列汇总日志（used_steps / seq_len）
    log_f_seq = None
    log_w_seq = None

    if log_path:
        import os, csv

        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        
        """
        # ---- 原有逐位日志 ----
        is_new = (not os.path.exists(log_path)) or (os.path.getsize(log_path) == 0)
        log_f = open(log_path, "a", newline="")
        
        log_w = csv.DictWriter(log_f, fieldnames=[
            "run_tag", "step", "pos", "aa", "n_allowed",
            "tok_model_argmax", "tok_final_argmax", "argmax_changed",
            "delta_model", "delta_usage", "R_usage_over_model",
            "beta", "w_selected", "w_max", "w_min",
            "pmax_model", "pmax_final",
        ])
        if is_new:
            log_w.writeheader()
        """

        # ---- 新增：每条序列一行汇总日志 ----
        if log_path.endswith(".csv"):
            seq_log_path = log_path[:-4] + "_seq.csv"
        else:
            seq_log_path = log_path + "_seq.csv"

        is_new_seq = (not os.path.exists(seq_log_path)) or (os.path.getsize(seq_log_path) == 0)
        log_f_seq = open(seq_log_path, "a", newline="")
        log_w_seq = csv.DictWriter(log_f_seq, fieldnames=[
            "run_tag",
            "seq_len",
            "used_steps",
            "max_steps",
            "sampling_method",
            "fill_schedule",
            "temperature",
            "top_p",
            "cai_beta",
            "cai_top_n",
            "cai_min_w",
            "bias_alpha",
            "bias_e_power",
            "beam_size",
            "beam_candidates_per_pos",
        ])
        if is_new_seq:
            log_w_seq.writeheader()

    def _safe_float(x):
        try:
            return float(x)
        except Exception:
            return float("nan")

    # ==== 你原来的 codon_w / id_logw 构建逻辑保持不变 ====
    codon_w = None
    id_logw = None
    if (codon_usage_table_path is not None) and (cai_beta > 0):
        codon_w = load_codon_usage_table_from_csv(codon_usage_table_path)
        id_logw = build_id_logw_from_codon_w_strict(
            tokenizer_vocab=tokenizer_vocab,
            codon_w=codon_w,
            aa_to_codon=aa_to_codon,
            include_stop=False,
            missing_w=1.0,
        ).to(device)

    # ==== allowed_ids_by_pos 构建逻辑保持不变 ====
    allowed_ids_by_pos = []
    for i in range(L):
        aa = aa_seq[i]
        ids = AA2IDS[aa]
        if codon_w is not None and (cai_top_n is not None or cai_min_w is not None):
            codons = aa_to_codon[aa]
            scored = [(c, float(codon_w.get(c, 0.0))) for c in codons if c in CODON2ID]
            if cai_min_w is not None:
                scored = [(c, w) for c, w in scored if w >= float(cai_min_w)]
            if cai_top_n is not None:
                scored = sorted(scored, key=lambda x: x[1], reverse=True)[: int(cai_top_n)]
            if scored:
                ids = [CODON2ID[c] for c, _ in scored if c in CODON2ID]
        allowed_ids_by_pos.append(torch.tensor(ids, device=device, dtype=torch.long))

    def fill_counts(remaining, step, steps):
        if fill_schedule == "geometric":
            ratio = 0.5 ** (step / max(1, steps - 1))
            k = max(1, int(ratio * remaining))
        else:
            k = max(1, int(math.ceil(remaining / max(1, steps - step))))
        return min(k, remaining)

    def apply_special_and_allowed(row_logits: torch.Tensor, allowed_ids: torch.Tensor):
        row = row_logits.clone()
        if special_token_ids:
            sp_ids = torch.tensor(special_token_ids, device=row.device, dtype=torch.long)
            sp_ids = sp_ids[(sp_ids >= 0) & (sp_ids < row.shape[0])]
            row[sp_ids] = float("-inf")

        mask = torch.full_like(row, float("-inf"))
        mask[allowed_ids] = 0.0
        row = row + mask

        if (id_logw is not None) and (cai_beta > 0):
            row[allowed_ids] = row[allowed_ids] + (cai_beta * id_logw[allowed_ids])
        return row

    def apply_temp_and_top_p(row_logits: torch.Tensor):
        row = row_logits / max(1e-6, temperature) if temperature != 1.0 else row_logits.clone()
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(row, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            to_remove = cum > top_p
            to_remove[..., 1:] = to_remove[..., :-1].clone()
            to_remove[..., 0] = False
            row[sorted_idx[to_remove]] = float("-inf")
        return row

    def pick_token_unbiased(row_logits: torch.Tensor):
        row = apply_temp_and_top_p(row_logits)
        probs = torch.softmax(row, dim=-1)
        tok = torch.multinomial(probs, 1).item()
        conf = probs.max().item()
        return tok, conf

    def pick_token_biased(row_logits: torch.Tensor):
        row = apply_temp_and_top_p(row_logits)
        p = torch.softmax(row, dim=-1)
        if bias_e_power is not None:
            alpha = math.e ** float(bias_e_power)
        elif bias_alpha is not None:
            alpha = float(bias_alpha)
        else:
            alpha = 1.5
        q = p.pow(alpha)
        q = q / q.sum()
        tok = torch.multinomial(q, 1).item()
        conf = q.max().item()
        return tok, conf

    def pick_token_greedy(row_logits: torch.Tensor):
        row = apply_temp_and_top_p(row_logits)
        tok = torch.argmax(row).item()
        conf = torch.softmax(row, dim=-1).max().item()
        return tok, conf

    def forward_logits(cur_seq: torch.Tensor):
        out = model(cur_seq, position_ids=None, inference_params=None, num_last_tokens=0, embedding=embedding).logits
        if out.dim() == 2:
            out = out.unsqueeze(0)
        return out[0]  # (L, V)

    def choose_k_positions_by_conf(logits_all: torch.Tensor, mask_pos: torch.Tensor, k: int):
        confs = []
        for pos in mask_pos.tolist():
            allowed = allowed_ids_by_pos[pos]
            row = apply_special_and_allowed(logits_all[pos], allowed)
            row = apply_temp_and_top_p(row)
            confs.append(torch.softmax(row, dim=-1).max().item())
        order = torch.tensor(confs).argsort(descending=True).tolist()
        return [mask_pos[o].item() for o in order[:k]]

    sampling_method = sampling_method.lower().strip()
    assert sampling_method in {"unbiased", "biased", "greedy", "beam"}

    # ===================== 新增：used_steps 统计 =====================
    used_steps = 0

    for step in range(max_steps):
        logits_all = forward_logits(seq)
        mask_pos = (seq[0] == MASK_ID).nonzero(as_tuple=False).flatten()
        if mask_pos.numel() == 0:
            break

        # 进入这一轮，说明至少用了 step+1 轮
        used_steps = step + 1

        k = fill_counts(len(mask_pos), step, max_steps)

        if sampling_method != "beam":
            fill_positions = choose_k_positions_by_conf(logits_all, mask_pos, k)
            pick_fn = {
                "unbiased": pick_token_unbiased,
                "biased":   pick_token_biased,
                "greedy":   pick_token_greedy,
            }[sampling_method]

            for pos in fill_positions:
                allowed = allowed_ids_by_pos[pos]

                row_model = logits_all[pos].clone()
                if special_token_ids:
                    sp_ids = torch.tensor(special_token_ids, device=row_model.device, dtype=torch.long)
                    sp_ids = sp_ids[(sp_ids >= 0) & (sp_ids < row_model.shape[0])]
                    row_model[sp_ids] = float("-inf")
                mask = torch.full_like(row_model, float("-inf"))
                mask[allowed] = 0.0
                row_model = row_model + mask

                row_final = apply_special_and_allowed(logits_all[pos], allowed)
                tok, _ = pick_fn(row_final)
                seq[0, pos] = tok

                if log_w is not None:
                    rm = row_model[allowed]
                    rf = row_final[allowed]
                    delta_model = (rm.max() - rm.min()).item() if rm.numel() > 0 else float("nan")

                    if (id_logw is not None) and (cai_beta > 0):
                        lw = id_logw[allowed]
                        delta_usage = (cai_beta * (lw.max() - lw.min())).item() if lw.numel() > 0 else 0.0
                        w_vals = torch.exp(lw)
                        w_max = w_vals.max().item() if w_vals.numel() > 0 else float("nan")
                        w_min = w_vals.min().item() if w_vals.numel() > 0 else float("nan")
                        w_selected = torch.exp(id_logw[tok]).item() if (tok < id_logw.numel()) else float("nan")
                    else:
                        delta_usage = 0.0
                        w_max = float("nan")
                        w_min = float("nan")
                        w_selected = float("nan")

                    R = delta_usage / (delta_model + 1e-6) if (delta_model == delta_model) else float("nan")
                    tok_model_argmax = int(torch.argmax(row_model).item())
                    tok_final_argmax = int(torch.argmax(row_final).item())
                    argmax_changed = int(tok_model_argmax != tok_final_argmax)
                    pmax_model = torch.softmax(row_model[allowed], dim=-1).max().item() if rm.numel() > 0 else float("nan")
                    pmax_final = torch.softmax(row_final[allowed], dim=-1).max().item() if rf.numel() > 0 else float("nan")

                    log_w.writerow({
                        "run_tag": run_tag,
                        "step": int(step),
                        "pos": int(pos),
                        "aa": aa_seq[int(pos)],
                        "n_allowed": int(allowed.numel()),
                        "tok_model_argmax": tok_model_argmax,
                        "tok_final_argmax": tok_final_argmax,
                        "argmax_changed": argmax_changed,
                        "delta_model": _safe_float(delta_model),
                        "delta_usage": _safe_float(delta_usage),
                        "R_usage_over_model": _safe_float(R),
                        "beta": _safe_float(cai_beta),
                        "w_selected": _safe_float(w_selected),
                        "w_max": _safe_float(w_max),
                        "w_min": _safe_float(w_min),
                        "pmax_model": _safe_float(pmax_model),
                        "pmax_final": _safe_float(pmax_final),
                    })

        else:
            fill_positions = choose_k_positions_by_conf(logits_all, mask_pos, k)
            beams = [(seq.clone(), 0.0)]

            for pos in fill_positions:
                new_beams = []
                for s, score in beams:
                    la = forward_logits(s)
                    allowed = allowed_ids_by_pos[pos]
                    row = apply_special_and_allowed(la[pos], allowed)
                    row = apply_temp_and_top_p(row)
                    log_probs = torch.log_softmax(row, dim=-1)
                    topv, topi = torch.topk(log_probs, k=min(beam_candidates_per_pos, allowed.numel()))
                    for lp, tid in zip(topv.tolist(), topi.tolist()):
                        s2 = s.clone()
                        s2[0, pos] = int(tid)
                        new_beams.append((s2, score + float(lp)))
                new_beams.sort(key=lambda x: x[1], reverse=True)
                beams = new_beams[:max(1, beam_size)]
            seq = beams[0][0]

        if (seq[0] == MASK_ID).sum().item() == 0:
            break

    # ===================== 新增：写每条序列汇总（seq_len / used_steps） =====================
    if log_w_seq is not None:
        seq_len = int(seq.shape[1])  # 一般等于 L；如果你后面允许追加 STOP，会反映最终长度
        log_w_seq.writerow({
            "run_tag": run_tag,
            "seq_len": seq_len,
            "used_steps": int(used_steps),
            "max_steps": int(max_steps),
            "sampling_method": sampling_method,
            "fill_schedule": fill_schedule,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "cai_beta": float(cai_beta),
            "cai_top_n": -1 if cai_top_n is None else int(cai_top_n),
            "cai_min_w": float("nan") if cai_min_w is None else float(cai_min_w),
            "bias_alpha": float("nan") if bias_alpha is None else float(bias_alpha),
            "bias_e_power": float("nan") if bias_e_power is None else float(bias_e_power),
            "beam_size": beam_size,
            "beam_candidates_per_pos": beam_candidates_per_pos,
        })
        log_f_seq.flush()

    if log_f is not None:
        log_f.close()
    if log_f_seq is not None:
        log_f_seq.close()

    return seq




@torch.inference_mode()
def decode_mask_predict_simple_v0(
    model,
    aa_seq: str,                    # 目标蛋白，不含 '*'
    tokenizer_vocab: dict,          # {token:str -> id:int}
    aa_to_codon: dict,
    max_steps: int = 12,
    fill_schedule: str = "linear",  # "linear" | "geometric"
    temperature: float = 1.0,
    top_p: float = 0.0,
    special_token_ids=None,
    mask_token: str = "<mask>",
    allow_stop: bool = True,
    device: str = "cuda",
    embedding=None,

    # ==== 新增：四种采样方法 ====
    sampling_method: str = "greedy",          # "unbiased" | "biased" | "greedy" | "beam"
    bias_alpha: float = None,                 # biased 采样用；若同时提供 bias_e_power，则忽略此项
    bias_e_power: float = 3,#None,               # 若给 2/3 等，则 alpha = e**bias_e_power
    beam_size: int = 8,                       # beam 用
    beam_candidates_per_pos: int = 3,         # 每个位置保留的候选数量（局部 K）

    codon_usage_table_path: str = None,
    cai_beta: float = 0.0,
    cai_top_n: int = None,
    cai_min_w: float = None,
    log_path: str = None,      # e.g., "./decode_influence_log.csv"
    run_tag: str = "",         # e.g., "beta0" / "beta2"

    
    
):
    """
    迭代 Mask-Predict。根据 sampling_method 切换：
      - unbiased: 直接从允许集合 softmax 分布抽样
      - biased  : 先做幂次偏置 q ∝ p^alpha 再抽样（alpha = e**bias_e_power 或 bias_alpha）
      - greedy  : 允许集合 argmax
      - beam    : 本轮要填的 k 个位置做逐位束搜索，每填一位就重算 logits，分数为累加 log prob
    """
    ID2CODON, CODON2ID = build_maps_from_vocab(tokenizer_vocab) # 不含STOP的同义集合 
    AA2IDS = make_AA2IDS(aa_to_codon, CODON2ID, include_stop=False) #print("AA2IDS",AA2IDS) 
    STOP_IDS = torch.tensor([CODON2ID[c] for c in aa_to_codon.get('*', []) if c in CODON2ID], device=device, dtype=torch.long) 
    assert mask_token in tokenizer_vocab, "词表需包含 [MASK]（或把实际掩码符号名传入 mask_token）" 
    MASK_ID = tokenizer_vocab[mask_token] 
    L = len(aa_seq) 
    seq = torch.full((1, L), MASK_ID, dtype=torch.long, device=device) # (1, L)

        # ===================== Logging setup =====================
    log_f = None
    if log_path:
        import os, csv
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        is_new = (not os.path.exists(log_path)) or (os.path.getsize(log_path) == 0)
        log_f = open(log_path, "a", newline="")
        log_w = csv.DictWriter(log_f, fieldnames=[
            "run_tag", "step", "pos", "aa", "n_allowed",
            "tok_model_argmax", "tok_final_argmax", "argmax_changed",
            "delta_model", "delta_usage", "R_usage_over_model",
            "beta", "w_selected", "w_max", "w_min",
            "pmax_model", "pmax_final"
        ])
        if is_new:
            log_w.writeheader()

    def _safe_float(x):
        try:
            return float(x)
        except Exception:
            return float("nan")


    codon_w = None
    id_logw = None
    if (codon_usage_table_path is not None) and (cai_beta > 0):
        codon_w = load_codon_usage_table_from_csv(codon_usage_table_path)
        id_logw = build_id_logw_from_codon_w_strict(
            tokenizer_vocab=tokenizer_vocab,
            codon_w=codon_w,
            aa_to_codon=aa_to_codon,
            include_stop=False,
            missing_w=1.0,
        ).to(device)


    # 允许 id（逐位缓存）
    #allowed_ids_by_pos = [torch.tensor(AA2IDS[aa_seq[i]], device=device, dtype=torch.long) for i in range(L)]

    allowed_ids_by_pos = []
    for i in range(L):
        aa = aa_seq[i]
        ids = AA2IDS[aa]

        # 硬约束：按 w 过滤/取 topN
        if codon_w is not None and (cai_top_n is not None or cai_min_w is not None):
            codons = aa_to_codon[aa]
            scored = [(c, float(codon_w.get(c, 0.0))) for c in codons if c in CODON2ID]
            if cai_min_w is not None:
                scored = [(c, w) for c, w in scored if w >= float(cai_min_w)]
            if cai_top_n is not None:
                scored = sorted(scored, key=lambda x: x[1], reverse=True)[: int(cai_top_n)]
            if scored:
                ids = [CODON2ID[c] for c, _ in scored if c in CODON2ID]
        #print(f"aa: {aa} and allowed codon ids: {ids}")

        allowed_ids_by_pos.append(torch.tensor(ids, device=device, dtype=torch.long))


    def fill_counts(remaining, step, steps):
        if fill_schedule == "geometric":
            ratio = 0.5 ** (step / max(1, steps - 1))
            k = max(1, int(ratio * remaining))
        else:
            k = max(1, int(math.ceil(remaining / max(1, steps - step))))
        return min(k, remaining)

    def apply_special_and_allowed(row_logits: torch.Tensor, allowed_ids: torch.Tensor):
        """屏蔽特殊 + 非允许 token；并叠加 CAI 软约束（仅作用于 allowed_ids）。"""
        row = row_logits.clone()
    
        # 1) 屏蔽特殊 token
        if special_token_ids:
            sp_ids = torch.tensor(special_token_ids, device=row.device, dtype=torch.long)
            sp_ids = sp_ids[(sp_ids >= 0) & (sp_ids < row.shape[0])]
            row[sp_ids] = float("-inf")
    
        # 2) 同义集合约束：只允许 allowed_ids
        mask = torch.full_like(row, float("-inf"))
        mask[allowed_ids] = 0.0
        row = row + mask
    
        # 3) CAI 软约束：logits += beta * log(w)，只加在 allowed_ids 上
        if (id_logw is not None) and (cai_beta > 0):
           row[allowed_ids] = row[allowed_ids] + (cai_beta * id_logw[allowed_ids])
    
        return row


    def apply_temp_and_top_p(row_logits: torch.Tensor):
        row = row_logits / max(1e-6, temperature) if temperature != 1.0 else row_logits.clone()
        # 行级 top-p（nucleus）
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(row, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            to_remove = cum > top_p
            to_remove[..., 1:] = to_remove[..., :-1].clone()
            to_remove[..., 0] = False
            row[sorted_idx[to_remove]] = float('-inf')
        return row

    def pick_token_unbiased(row_logits: torch.Tensor):
        row = apply_temp_and_top_p(row_logits)
        probs = torch.softmax(row, dim=-1)
        tok = torch.multinomial(probs, 1).item()
        # 置信度用 max prob（用于排序填充）
        conf = probs.max().item()
        return tok, conf

    def pick_token_biased(row_logits: torch.Tensor):
        # 在 softmax 概率上做幂次偏置
        row = apply_temp_and_top_p(row_logits)
        p = torch.softmax(row, dim=-1)
        alpha = None
        if bias_e_power is not None:
            alpha = math.e ** float(bias_e_power)
        elif bias_alpha is not None:
            alpha = float(bias_alpha)
        else:
            alpha = 1.5  # 合理默认

        q = p.pow(alpha)
        q = q / q.sum()
        tok = torch.multinomial(q, 1).item()
        conf = q.max().item()
        return tok, conf

    def pick_token_greedy(row_logits: torch.Tensor):
        row = apply_temp_and_top_p(row_logits)
        tok = torch.argmax(row).item()
        conf = torch.softmax(row, dim=-1).max().item()
        return tok, conf

    def forward_logits(cur_seq: torch.Tensor):
        out = model(cur_seq, position_ids=None, inference_params=None, num_last_tokens=0, embedding=embedding).logits
        if out.dim() == 2:
            out = out.unsqueeze(0)
        return out[0]  # (L, V)

    def choose_k_positions_by_conf(logits_all: torch.Tensor, mask_pos: torch.Tensor, k: int):
        """用 max prob 置信度对候选位置排序，取前 k 个"""
        confs = []
        for pos in mask_pos.tolist():
            allowed = allowed_ids_by_pos[pos]
            row = apply_special_and_allowed(logits_all[pos], allowed)
            row = apply_temp_and_top_p(row)
            confs.append(torch.softmax(row, dim=-1).max().item())
        order = torch.tensor(confs).argsort(descending=True).tolist()
        return [mask_pos[o].item() for o in order[:k]]

    sampling_method = sampling_method.lower().strip()
    assert sampling_method in {"unbiased", "biased", "greedy", "beam"}, \
        "sampling_method 必须是 {'unbiased','biased','greedy','beam'}"

    for step in range(max_steps):
        logits_all = forward_logits(seq)                      # (L, V)
        mask_pos = (seq[0] == MASK_ID).nonzero(as_tuple=False).flatten()
        if mask_pos.numel() == 0:
            break

        # 本轮准备填入的数量
        k = fill_counts(len(mask_pos), step, max_steps)

        if sampling_method != "beam":
            # ---- 三种逐位策略：unbiased / biased / greedy ----
            # 先按置信度排序填入的位点，避免早期把低置信位硬填死
            fill_positions = choose_k_positions_by_conf(logits_all, mask_pos, k)
            pick_fn = {
                "unbiased": pick_token_unbiased,
                "biased":   pick_token_biased,
                "greedy":   pick_token_greedy,
            }[sampling_method]
            """
            for pos in fill_positions:
                allowed = allowed_ids_by_pos[pos]
                row = apply_special_and_allowed(logits_all[pos], allowed)
                tok, _ = pick_fn(row)
                seq[0, pos] = tok
            """
            for pos in fill_positions:
                allowed = allowed_ids_by_pos[pos]

                # -------- 1) 仅模型项：不加 beta*logw，只做 special+allowed mask --------
                row_model = logits_all[pos].clone()

                # 屏蔽特殊 token
                if special_token_ids:
                    sp_ids = torch.tensor(special_token_ids, device=row_model.device, dtype=torch.long)
                    sp_ids = sp_ids[(sp_ids >= 0) & (sp_ids < row_model.shape[0])]
                    row_model[sp_ids] = float("-inf")

                # 只允许 allowed_ids
                mask = torch.full_like(row_model, float("-inf"))
                mask[allowed] = 0.0
                row_model = row_model + mask

                # -------- 2) 最终项：模型 + usage 偏置（你原来的 apply_special_and_allowed）--------
                row_final = apply_special_and_allowed(logits_all[pos], allowed)

                # -------- 3) 采样/贪心等使用 row_final（保持你原逻辑不变）--------
                tok, _ = pick_fn(row_final)
                seq[0, pos] = tok

                # -------- 4) 记录影响力（可选）--------
                if log_f is not None:
                    # 只在 allowed 集合上比较幅度
                    rm = row_model[allowed]
                    rf = row_final[allowed]

                    # delta_model: 仅模型在同义集合内的logit范围
                    delta_model = (rm.max() - rm.min()).item() if rm.numel() > 0 else float("nan")

                    # delta_usage: beta*logw 在同义集合内的范围
                    if (id_logw is not None) and (cai_beta > 0):
                        lw = id_logw[allowed]
                        delta_usage = (cai_beta * (lw.max() - lw.min())).item() if lw.numel() > 0 else 0.0
                        w_vals = torch.exp(lw)  # w = exp(logw)
                        w_max = w_vals.max().item() if w_vals.numel() > 0 else float("nan")
                        w_min = w_vals.min().item() if w_vals.numel() > 0 else float("nan")
                        # 被选token的 w（若token不在allowed或无logw则NaN）
                        w_selected = torch.exp(id_logw[tok]).item() if (tok < id_logw.numel()) else float("nan")
                    else:
                        delta_usage = 0.0
                        w_max = float("nan")
                        w_min = float("nan")
                        w_selected = float("nan")

                    R = delta_usage / (delta_model + 1e-6) if (delta_model == delta_model) else float("nan")

                    tok_model_argmax = int(torch.argmax(row_model).item())
                    tok_final_argmax = int(torch.argmax(row_final).item())
                    argmax_changed = int(tok_model_argmax != tok_final_argmax)

                    # 置信度（max prob）
                    pmax_model = torch.softmax(row_model[allowed], dim=-1).max().item() if rm.numel() > 0 else float("nan")
                    pmax_final = torch.softmax(row_final[allowed], dim=-1).max().item() if rf.numel() > 0 else float("nan")

                    log_w.writerow({
                        "run_tag": run_tag,
                        "step": int(step),
                        "pos": int(pos),
                        "aa": aa_seq[int(pos)],
                        "n_allowed": int(allowed.numel()),
                        "tok_model_argmax": tok_model_argmax,
                        "tok_final_argmax": tok_final_argmax,
                        "argmax_changed": argmax_changed,
                        "delta_model": _safe_float(delta_model),
                        "delta_usage": _safe_float(delta_usage),
                        "R_usage_over_model": _safe_float(R),
                        "beta": _safe_float(cai_beta),
                        "w_selected": _safe_float(w_selected),
                        "w_max": _safe_float(w_max),
                        "w_min": _safe_float(w_min),
                        "pmax_model": _safe_float(pmax_model),
                        "pmax_final": _safe_float(pmax_final),
                    })

        else:
            # ---- 束搜索（逐位展开；每填一位都前向重算）----
            fill_positions = choose_k_positions_by_conf(logits_all, mask_pos, k)
            beams = [(seq.clone(), 0.0)]  # (sequence, score)

            for pos in fill_positions:
                new_beams = []
                for s, score in beams:
                    # 基于当前 beam 的序列重算 logits
                    la = forward_logits(s)
                    allowed = allowed_ids_by_pos[pos]
                    row = apply_special_and_allowed(la[pos], allowed)
                    row = apply_temp_and_top_p(row)
                    log_probs = torch.log_softmax(row, dim=-1)
                    # 只扩展该位的前 K 个候选
                    topv, topi = torch.topk(log_probs, k=min(beam_candidates_per_pos, allowed.numel()))
                    for lp, tid in zip(topv.tolist(), topi.tolist()):
                        s2 = s.clone()
                        s2[0, pos] = int(tid)
                        new_beams.append((s2, score + float(lp)))
                # 截断到 beam_size
                new_beams.sort(key=lambda x: x[1], reverse=True)
                beams = new_beams[:max(1, beam_size)]

            # 采用当前最优 beam 作为本轮结果
            seq = beams[0][0]

        # 若已全部填满则退出
        if (seq[0] == MASK_ID).sum().item() == 0:
            break

    # 如需 STOP，可在此按需追加（默认关闭以免破坏定长）
    # if allow_stop and '*' in aa_to_codon:
    #     stop_ids = [CODON2ID[c] for c in aa_to_codon['*'] if c in CODON2ID]
    #     if stop_ids:
    #         seq = torch.cat([seq, torch.tensor([[stop_ids[0]]], device=device)], dim=1)

    
    if log_f is not None:
        log_f.close()

    return seq


@torch.inference_mode()
def decode(
    input_ids,
    model,
    max_length,
    top_k=1,
    top_p=0.0,
    min_p=0.0,
    temperature=1.0,
    repetition_penalty=1.0,
    eos_token_id=None,
    teacher_outputs=None,
    vocab_size=None,
    cg=False,
    enable_timing=False,
    output_scores=False,
    streamer: Optional[TextStreamer] = None,
    embedding=None,  # 新增参数
    special_token_ids=None,  # 新增参数
    aa_seq=None, # 新增参数
    aa_to_codon=None, # 新增参数
    tokenizer_vocab=None, # 新增参数
    codon_usage_table_path: str = None,  # csv路径
    cai_beta: float = 0.0,               # 软约束强度：logits += cai_beta*log(w)
    cai_top_n: int = None,               # 硬约束：每AA只留topN（可选）
    cai_min_w: float = None,             # 硬约束：每AA只留w>=阈值（可选）
):
    """Decoding, either greedy or with top-k or top-p sampling.
    If top-k = 0, don't limit the number of candidates (pure sampling).
    Top-k and top-p can be used together. If top_k > 0 and top_p > 0, then top-k is applied first,
    then top-p.
    We assume that all sequences in the same batch have the same length.

    Arguments:
        input_ids: (batch, seq_len)
        max_length: int
        teacher_outputs (optional): (batch, seq_len). If provided, instead of sampling from the
            logits, the next token is taken from the teacher_outputs. Useful for testing.
    Returns: GreedySearchDecoderOnlyOutput or SampleDecoderOnlyOutput, with the following fields:
        sequences: (batch, max_length)
        scores: tuples of (batch, vocab_size)
    """
   
    if streamer is not None:
        streamer.put(input_ids.cpu())

    batch_size, seqlen_og = input_ids.shape
    teacher_output_len = teacher_outputs.shape[1] if teacher_outputs is not None else 0
    if cg:
        if not hasattr(model, "_decoding_cache"):
            model._decoding_cache = None
        model._decoding_cache = update_graph_cache(
            model,
            model._decoding_cache,
            batch_size,
            seqlen_og,
            max_length,
        )
        inference_params = model._decoding_cache.inference_params
        inference_params.reset(max_length, batch_size)
    else:
        inference_params = InferenceParams(max_seqlen=max_length, max_batch_size=batch_size)
            
    def get_logits(input_ids, inference_params):
        decoding = inference_params.seqlen_offset > 0
        if decoding:
            position_ids = torch.full(
                (batch_size, 1),
                inference_params.seqlen_offset,
                dtype=torch.long,
                device=input_ids.device,
            )
        else:
            position_ids = None
        if not cg or not decoding:
            logits = model(
                input_ids,
                position_ids=position_ids,
                inference_params=inference_params,
                num_last_tokens=1,
                embedding=embedding  # 传入嵌入
            ).logits.squeeze(dim=1)
        else:
            logits = model._decoding_cache.run(
                input_ids, position_ids, inference_params.seqlen_offset
            ).squeeze(dim=1)
        return logits[..., :vocab_size] if vocab_size is not None else logits

    def sample_tokens(logits, inference_params):
        if teacher_outputs is None or teacher_output_len <= inference_params.seqlen_offset:
            token = sample(logits, top_k=top_k, top_p=top_p, min_p=min_p, temperature=temperature)
        else:
            token = teacher_outputs[:, inference_params.seqlen_offset]
        # return rearrange(token, "b -> b 1")
        return token.unsqueeze(1)

    def should_stop(current_token, inference_params):
        #print(inference_params.seqlen_offset)
        #print(current_token)
        if inference_params.seqlen_offset == 0:
            return False
        stop_codons = torch.tensor([52, 54, 60], device=current_token.device)
        #print("stop codons", stop_codons)
        if (current_token.unsqueeze(-1) == stop_codons).any(dim=-1).any():
            #print("stop codons detected")
            return True
        if eos_token_id is not None and (current_token == eos_token_id).all():
            return True
        if inference_params.seqlen_offset >= max_length - 1:
            return True
        return False

    start = torch.cuda.Event(enable_timing=enable_timing)
    end = torch.cuda.Event(enable_timing=enable_timing)

    if enable_timing:
        start.record()
    scores, sequences = [], [input_ids]
    sequences_cat = input_ids
    #用于跟踪当前生成到第几个密码子位置
    #如果包含BOS等起始Token，请确保step_idx对齐到第一个密码子的位置
    step_idx = 0
    codon_to_id = build_codon_to_id(tokenizer_vocab,aa_to_codon) 

    codon_w = None
    id_logw = None
    if codon_usage_table_path is not None:
        codon_w = load_codon_usage_table_from_csv(codon_usage_table_path)
        id_logw = build_id_logw_from_codon_w(tokenizer_vocab, codon_w).to(input_ids.device)

    #print(sequences, flush=True)
    while not should_stop(sequences[-1], inference_params):
        logits = get_logits(sequences[-1], inference_params)
        # filter out special tokens
        #special_token_ids = [0, 1, 2, 3, 68, 69, 70]
        #print(special_token_ids)
        # 过滤特殊Token
        filter_special_tokens(logits, special_token_ids)
        #同义密码子约束：仅仅允许当前氨基酸对应的密码子
        #注意：如果step_idx < len(aa_seq),说明已经达到目标长度，可直接停止或者只允许终止子
        #if step_idx < len(aa_seq):
        #    # 过滤非终止密码子
        #    logits = apply_synonym_constraint(logits, aa_seq, step_idx,aa_to_codon,codon_to_id)
        if step_idx < len(aa_seq):
            # 硬约束（可选）：cai_top_n / cai_min_w
            logits = apply_synonym_constraint_with_cai(
                logits, aa_seq, step_idx,
                AA_TO_CODON=aa_to_codon,
                codon_to_id=codon_to_id,
                codon_w=codon_w,
                cai_top_n=cai_top_n,
                cai_min_w=cai_min_w,
            )
            
            # 软约束：logits += cai_beta * log(w)
            if id_logw is not None and cai_beta > 0:
                logits = logits + (cai_beta * id_logw[: logits.shape[-1]])

        else:
            # 超出 aa_seq 长度后的策略：例如仅允许终止子，或直接 should_stop
            stop_codons = aa_to_codon['*']
            allowed_ids = [codon_to_id[c] for c in stop_codons if c in codon_to_id]
            if len(allowed_ids) > 0:
                vocab_size = logits.shape[-1]
                device = logits.device
                mask = torch.full((vocab_size,), -1e9, device=device)
                mask[allowed_ids] = 0.0
                if logits.dim() == 1:
                    logits = logits + mask
                else:
                    logits = logits + mask.unsqueeze(0)
        if output_scores:
            scores.append(logits.clone())
        inference_params.seqlen_offset += sequences[-1].shape[1]
        if repetition_penalty == 1.0:
            sampled_tokens = sample_tokens(logits, inference_params)
        else:
            logits = modify_logit_for_repetition_penalty(
                logits, sequences_cat, repetition_penalty
            )
            sampled_tokens = sample_tokens(logits, inference_params)
            sequences_cat = torch.cat([sequences_cat, sampled_tokens], dim=1)
        sequences.append(sampled_tokens)
        step_idx += 1
        if streamer is not None:
            streamer.put(sampled_tokens.cpu())
    if streamer is not None:
        streamer.end()
    if enable_timing:
        end.record()
        torch.cuda.synchronize()
        print(f"Prompt processing + decoding time: {(start.elapsed_time(end)):.0f}ms")
    return GenerateDecoderOnlyOutput(sequences=torch.cat(sequences, dim=1), scores=tuple(scores))


class GenerationMixin:
    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        raise NotImplementedError

    def generate(
        self,
        input_ids,
        embedding,  # 新增参数
        max_length,  # 新增参数
        top_k=1,
        top_p=0.0,
        min_p=0.0,
        temperature=1.0,
        return_dict_in_generate=False,
        output_scores=False,
        condition=None,  # 新增条件参数  
        special_token_ids = None,
        aa_seq=None, # 新增参数
        aa_to_codon=None, # 新增参数
        tokenizer_vocab=None, # 新增参数
        use_mask_predict: bool = True, 
        mask_predict_steps: int = 8,
        fill_schedule: str = "linear", 
        sampling_method: str = "greedy",          # "unbiased" | "biased" | "greedy" | "beam"
        bias_alpha: float = None,                 # biased 采样用；若同时提供 bias_e_power，则忽略此项
        bias_e_power: float = 3,#None,               # 若给 2/3 等，则 alpha = e**bias_e_power
        beam_size: int = 8,                       # beam 用
        beam_candidates_per_pos: int = 3,         # 每个位置保留的候选数量（局部 K）
        codon_usage_table_path: str = None,
        cai_beta: float = 0.0,
        cai_top_n: int = None,
        cai_min_w: float = None,
        log_path: str = None,      # e.g., "./decode_influence_log.csv"
        run_tag: str = "",         # e.g., "beta0" / "beta2"

        
        **kwargs,
    ):
        if use_mask_predict:
            seq = decode_mask_predict_simple(
                model=self,
                aa_seq=aa_seq,
                tokenizer_vocab=tokenizer_vocab,
                aa_to_codon=aa_to_codon,
                max_steps=mask_predict_steps,
                fill_schedule=fill_schedule,
                temperature=temperature,
                top_p=top_p,
                special_token_ids=special_token_ids,
                embedding=embedding,
                device=next(iter(self.parameters())).device,
                sampling_method=sampling_method,
                bias_alpha=bias_alpha,
                bias_e_power=bias_e_power,
                beam_size=beam_size,
                beam_candidates_per_pos=beam_candidates_per_pos,
                codon_usage_table_path = codon_usage_table_path,
                cai_beta = cai_beta,
                cai_top_n = cai_top_n,
                cai_min_w = cai_min_w,
                log_path = log_path,
                 run_tag =  run_tag,
            )
            return seq if return_dict_in_generate else seq
        else:
            output = decode(
                input_ids, 
                self, 
                max_length, 
                top_k=top_k, 
                top_p=top_p, 
                min_p=min_p, 
                temperature=temperature,
                output_scores=output_scores,
                embedding=embedding,  # 传入蛋白质embedding
                special_token_ids=special_token_ids,
                aa_seq = aa_seq,
                aa_to_codon = aa_to_codon,
                tokenizer_vocab = tokenizer_vocab,
                **kwargs
            )
            if not output_scores:
                output.scores = None
            return output if return_dict_in_generate else output.sequences


@dataclass
class DecodingCGCache:
    max_batch_size: int = 0
    max_seqlen: int = 0
    device = None
    dtype = None
    callables: dict = field(default_factory=dict)
    mempool = None
    inference_params: Optional[InferenceParams] = None
    run: Optional[Callable] = None


@torch.inference_mode()
def update_graph_cache(
    model,
    cache,
    batch_size,
    seqlen_og,
    max_seqlen,
    decoding_seqlens=(1,),
    dtype=None,
    n_warmups=2,
):
    if cache is None:
        cache = DecodingCGCache()
    param_example = next(iter(model.parameters()))
    device = param_example.device
    if dtype is None:
        dtype = param_example.dtype
    if (
        (device, dtype) != (cache.device, cache.dtype)
        or batch_size > cache.max_batch_size
        or max_seqlen > cache.max_seqlen
    ):  # Invalidate the cache
        cache.callables = {}
        cache.mempool = None
        cache.inference_params = None
        gc.collect()
        cache.device, cache.dtype = device, dtype
        cache.max_batch_size, cache.max_seqlen = batch_size, max_seqlen
        assert hasattr(model, "allocate_inference_cache"), "CUDA graph decoding requires that the model has a method allocate_inference_cache"
        inf_cache = model.allocate_inference_cache(batch_size, max_seqlen, dtype)
        lengths_per_sample = torch.full((batch_size,), seqlen_og, dtype=torch.int32, device=device)
        cache.inference_params = InferenceParams(
            max_seqlen=max_seqlen,
            max_batch_size=batch_size,
            seqlen_offset=seqlen_og,
            key_value_memory_dict=inf_cache,
            lengths_per_sample=lengths_per_sample,
        )
        cache.mempool = torch.cuda.graphs.graph_pool_handle()
    for decoding_seqlen in decoding_seqlens:
        if (batch_size, decoding_seqlen) not in cache.callables:
            cache.callables[batch_size, decoding_seqlen] = capture_graph(
                model,
                cache.inference_params,
                batch_size,
                max_seqlen,
                decoding_seqlen=decoding_seqlen,
                mempool=cache.mempool,
                n_warmups=n_warmups,
            )

    def dispatch(input_ids, position_ids, seqlen):
        batch_size, decoding_seqlen = input_ids.shape[:2]
        return cache.callables[batch_size, decoding_seqlen](input_ids, position_ids, seqlen)

    cache.run = dispatch
    cache.inference_params.seqlen_offset = 0  # Reset so it's not confusing
    return cache


def capture_graph(
    model, inference_params, batch_size, max_seqlen, decoding_seqlen=1, mempool=None, n_warmups=2
):
    device = next(iter(model.parameters())).device
    input_ids = torch.full((batch_size, decoding_seqlen), 0, dtype=torch.long, device=device)
    position_ids = torch.full((batch_size, decoding_seqlen), 0, dtype=torch.long, device=device)
    seqlen_offset_og = inference_params.seqlen_offset
    inference_params.seqlen_offset = max_seqlen - decoding_seqlen
    inference_params.lengths_per_sample[:] = inference_params.seqlen_offset

    # Warmup before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(n_warmups):
            logits = model(
                input_ids,
                position_ids=position_ids,
                inference_params=inference_params,
                num_last_tokens=decoding_seqlen,
            ).logits
        s.synchronize()
        # This might be needed for correctness if we run with NCCL_GRAPH_MIXING_SUPPORT=0,
        # which requires that graph launch and non-captured launch to not overlap (I think,
        # that's how I interpret the documentation). I'm not sure if this is required.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
    torch.cuda.current_stream().wait_stream(s)
    # Captures the graph
    # To allow capture, automatically sets a side stream as the current stream in the context
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=mempool):
        logits = model(
            input_ids,
            position_ids=position_ids,
            inference_params=inference_params,
            num_last_tokens=decoding_seqlen,
        ).logits

    def run(new_input_ids, new_position_ids, seqlen):
        inference_params.lengths_per_sample[:] = seqlen
        input_ids.copy_(new_input_ids)
        position_ids.copy_(new_position_ids)
        graph.replay()
        return logits.clone()

    inference_params.seqlen_offset = seqlen_offset_og
    return run
