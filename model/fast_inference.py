"""
KV-cached autoregressive inference for Kronos.

`auto_regressive_inference` in kronos.py re-runs the whole transformer over the
full context for every generated step. This module caches the self-attention
keys/values so each step only processes the newly generated token, which gives
the same predictions (up to float rounding) at a fraction of the cost.

It also exposes two things the original function hides:
  * every sample path (instead of only their mean), so callers can compute
    up-probabilities, quantiles and predicted volatility;
  * the tokenizer's reconstruction of the input context, so forecasts can be
    measured against the reconstructed last bar (see `KronosFastPredictor`).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model.kronos import sample_from_logits, calc_time_stamps


def _rope(inv_freq, positions):
    freqs = torch.outer(positions.to(inv_freq.dtype), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None], emb.sin()[None, None]


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


class _KVCache:
    def __init__(self, n_layers):
        self.k = [None] * n_layers
        self.v = [None] * n_layers
        self.hidden = None  # final normed hidden states, used by the s2 dependency layer
        self.length = 0


def _forward_new_tokens(model, s1_ids, s2_ids, stamp, cache):
    """Run the transformer on new tokens only, appending to `cache`.
    Returns normed hidden states of the new tokens [B, n, d]."""
    x = model.embedding([s1_ids, s2_ids])
    if stamp is not None:
        x = x + model.time_emb(stamp)
    B, n, _ = x.shape
    pos0 = cache.length
    positions = torch.arange(pos0, pos0 + n, device=x.device)
    for i, block in enumerate(model.transformer):
        attn = block.self_attn
        h = block.norm1(x)
        q = attn.q_proj(h).view(B, n, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(B, n, attn.n_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(B, n, attn.n_heads, attn.head_dim).transpose(1, 2)
        cos, sin = _rope(attn.rotary.inv_freq, positions)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if cache.k[i] is not None:
            k = torch.cat([cache.k[i], k], dim=2)
            v = torch.cat([cache.v[i], v], dim=2)
        cache.k[i], cache.v[i] = k, v
        if n > 1:
            # prefill: causal over the new tokens (cache is empty here)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, n, attn.d_model)
        x = x + attn.out_proj(out)
        x = x + block.ffn(block.norm2(x))
    x = model.norm(x)
    cache.hidden = x if cache.hidden is None else torch.cat([cache.hidden, x], dim=1)
    cache.length += n
    return x


def _decode_s2_last(model, cache, s1_sample):
    """s2 logits for the last position, given the sampled s1 token [B, 1].
    Mirrors `model.decode_s2(context, s1_sample)[:, -1]` as called by the
    original inference (length-1 query, so RoPE uses position 0 throughout)."""
    dep = model.dep_layer
    ca = dep.cross_attn
    ctx = cache.hidden
    B, L, _ = ctx.shape
    sib = model.embedding.emb_s1(s1_sample)  # [B, 1, d]
    q = ca.q_proj(sib).view(B, 1, ca.n_heads, ca.head_dim).transpose(1, 2)
    k = ca.k_proj(ctx).view(B, L, ca.n_heads, ca.head_dim).transpose(1, 2)
    v = ca.v_proj(ctx).view(B, L, ca.n_heads, ca.head_dim).transpose(1, 2)
    cos, sin = _rope(ca.rotary.inv_freq, torch.zeros(1, device=ctx.device))
    q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
    out = F.scaled_dot_product_attention(q, k, v)
    out = out.transpose(1, 2).contiguous().view(B, 1, ca.d_model)
    x2 = dep.norm(ctx[:, -1:, :] + ca.out_proj(out))
    return model.head.cond_forward(x2)[:, -1, :]


@torch.no_grad()
def fast_auto_regressive_inference(tokenizer, model, x, x_stamp, y_stamp, pred_len, clip=5,
                                   T=1.0, top_k=0, top_p=0.99, sample_count=5):
    """Same contract as kronos.auto_regressive_inference, but KV-cached.

    Returns decoded sequences for every sample: [B, sample_count, L + pred_len, F]
    (input context reconstruction followed by the forecast).
    Context + pred_len must fit in the model's trained context (512).
    """
    x = torch.clip(x, -clip, clip)
    B = x.size(0)
    x = x.repeat_interleave(sample_count, dim=0)
    x_stamp = x_stamp.repeat_interleave(sample_count, dim=0)
    y_stamp = y_stamp.repeat_interleave(sample_count, dim=0)

    s1, s2 = tokenizer.encode(x, half=True)
    cache = _KVCache(len(model.transformer))
    hidden = _forward_new_tokens(model, s1, s2, x_stamp, cache)

    gen1, gen2 = [], []
    for i in range(pred_len):
        s1_logits = model.head(hidden[:, -1, :])
        s1_next = sample_from_logits(s1_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
        s2_logits = _decode_s2_last(model, cache, s1_next)
        s2_next = sample_from_logits(s2_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
        gen1.append(s1_next)
        gen2.append(s2_next)
        if i < pred_len - 1:
            hidden = _forward_new_tokens(model, s1_next, s2_next, y_stamp[:, i:i + 1, :], cache)

    full1 = torch.cat([s1] + gen1, dim=1)
    full2 = torch.cat([s2] + gen2, dim=1)
    z = tokenizer.decode([full1, full2], half=True)
    return z.reshape(B, sample_count, z.size(1), z.size(2)).cpu().numpy()


class KronosFastPredictor:
    """Batch predictor built on the cached inference.

    `predict_batch` returns, per series, an array of sample paths
    [sample_count, pred_len, 6] in price units and the reconstructed last bar.
    Use `anchor=True` results (forecast / reconstructed last close) for
    direction and return estimates: the tokenizer's reconstruction error on
    the last bar is of the same size as a typical one-day move, so comparing
    the forecast to the *actual* last close adds noise.
    """
    cols = ['open', 'high', 'low', 'close', 'volume', 'amount']

    def __init__(self, model, tokenizer, device="cpu", clip=5):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer.to(device).eval()
        self.device = device
        self.clip = clip

    def predict_batch(self, df_list, x_ts_list, y_ts_list, pred_len, T=1.0, top_k=0, top_p=0.9,
                      sample_count=10, norm="window"):
        """norm="window": mean/std of the input window (original behaviour).
        norm="pad": mean/std of the window plus `pred_len` copies of the last bar.
        The released weights appear to have been trained with mean/std taken over
        the whole lookback+forecast window (see finetune/dataset.py before #227),
        so the model expects the future to stay inside the normalised range and
        forecasts strong reversion whenever the last bar sits far from the window
        mean (e.g. after a rally). Padding with a flat, naive continuation makes
        the statistics resemble training without using any future data."""
        xs, xst, yst, means, stds = [], [], [], [], []
        for df, xt, yt in zip(df_list, x_ts_list, y_ts_list):
            df = df.copy()
            if 'volume' not in df:
                df['volume'] = 0.0
            if 'amount' not in df:
                df['amount'] = df['volume'] * df[['open', 'high', 'low', 'close']].mean(axis=1)
            x = df[self.cols].values.astype(np.float32)
            stat = np.concatenate([x, np.repeat(x[-1:], pred_len, 0)]) if norm == "pad" else x
            m, s = stat.mean(0), stat.std(0)
            xs.append(np.clip((x - m) / (s + 1e-5), -self.clip, self.clip))
            xst.append(calc_time_stamps(pd.Series(xt)).values.astype(np.float32))
            yst.append(calc_time_stamps(pd.Series(yt)).values.astype(np.float32))
            means.append(m)
            stds.append(s)
        t = lambda a: torch.from_numpy(np.stack(a)).to(self.device)
        z = fast_auto_regressive_inference(self.tokenizer, self.model, t(xs), t(xst), t(yst), pred_len,
                                           self.clip, T, top_k, top_p, sample_count)
        out = []
        for i in range(len(df_list)):
            zi = z[i] * (stds[i] + 1e-5) + means[i]          # [S, L+pred, 6]
            out.append({
                "paths": zi[:, -pred_len:, :],
                "recon_last": zi[:, -pred_len - 1, :].mean(0),
            })
        return out
