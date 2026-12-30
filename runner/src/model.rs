//! Exact inference architecture of the Pirate trainer: interleaved RoPE,
//! per-head Q/K RMSNorm, ReLU squared, tied embeddings and logit softcap.
use anyhow::{bail, ensure, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{embedding, linear_no_bias, Embedding, Linear, Module, VarBuilder};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Config {
    pub vocab: usize, pub dim: usize, pub heads: usize, pub layers: usize,
    pub ctx: usize,
    #[serde(default = "default_rope")] pub rope_base: f64,
    #[serde(default)] pub softcap: f64,
}
fn default_rope() -> f64 { 10000.0 }
impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(self.vocab > 4 && self.vocab <= 65536, "unsupported vocabulary size");
        ensure!(self.heads > 0 && self.dim > 0 && self.dim % self.heads == 0 && (self.dim / self.heads) % 2 == 0, "invalid attention dimensions");
        ensure!(self.layers > 0 && self.layers <= 64 && self.dim <= 4096 && self.ctx > 1 && self.ctx <= 32768, "configuration exceeds supported limits");
        ensure!(self.rope_base.is_finite() && self.rope_base > 1.0 && self.softcap.is_finite() && self.softcap >= 0.0, "invalid RoPE base or softcap");
        Ok(())
    }
}
struct Norm { weight: Tensor }
impl Norm {
    fn load(dim: usize, vb: VarBuilder<'_>) -> Result<Self> { Ok(Self { weight: vb.get(dim, "w")? }) }
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let scale = x.sqr()?.mean_keepdim(D::Minus1)?.affine(1.0, 1e-6)?.sqrt()?;
        x.broadcast_div(&scale)?.broadcast_mul(&self.weight)
    }
}
struct Block { n1: Norm, n2: Norm, qn: Norm, kn: Norm, qkv: Linear, proj: Linear, up: Linear, down: Linear }
impl Block {
    fn load(cfg: &Config, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self { n1: Norm::load(cfg.dim, vb.pp("n1"))?, n2: Norm::load(cfg.dim, vb.pp("n2"))?,
            qn: Norm::load(cfg.dim / cfg.heads, vb.pp("qn"))?, kn: Norm::load(cfg.dim / cfg.heads, vb.pp("kn"))?,
            qkv: linear_no_bias(cfg.dim, 3 * cfg.dim, vb.pp("qkv"))?, proj: linear_no_bias(cfg.dim, cfg.dim, vb.pp("proj"))?,
            up: linear_no_bias(cfg.dim, 4 * cfg.dim, vb.pp("up"))?, down: linear_no_bias(4 * cfg.dim, cfg.dim, vb.pp("down"))? })
    }
}
pub struct Model {
    pub cfg: Config, embedding: Embedding, blocks: Vec<Block>, norm: Norm,
    cos: Tensor, sin: Tensor, cache: Vec<Option<(Tensor, Tensor)>>, pos: usize,
    pub context: usize,
}
impl Model {
    pub fn load(folder: &Path, context_cap: usize) -> Result<Self> {
        let cfg: Config = serde_json::from_slice(&std::fs::read(folder.join("config.json"))?)?;
        cfg.validate()?;
        let device = Device::Cpu;
        let path = folder.join("model.safetensors");
        // Candle validates the safetensors header/shapes. This file must remain
        // unchanged for the lifetime of this memory mapping.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &device)? };
        Self::from_builder(cfg, context_cap, vb)
    }
    fn from_builder(cfg: Config, context_cap: usize, vb: VarBuilder<'_>) -> Result<Self> {
        cfg.validate()?;
        let context = cfg.ctx.min(context_cap);
        ensure!(context > 1, "context cap must exceed one token");
        let embedding = embedding(cfg.vocab, cfg.dim, vb.pp("tok"))?;
        let mut blocks = Vec::new();
        for i in 0..cfg.layers { blocks.push(Block::load(&cfg, vb.pp(format!("blocks.{i}")))?); }
        let norm = Norm::load(cfg.dim, vb.pp("norm"))?;
        let hd = cfg.dim / cfg.heads;
        let mut angles = Vec::with_capacity(context * hd / 2);
        for p in 0..context { for j in 0..hd / 2 { angles.push((p as f64 / cfg.rope_base.powf((2 * j) as f64 / hd as f64)) as f32); } }
        let angles = Tensor::from_vec(angles, (context, hd / 2), vb.device())?;
        let cache = (0..cfg.layers).map(|_| None).collect();
        Ok(Self { cfg, embedding, blocks, norm, cos: angles.cos()?, sin: angles.sin()?, cache, pos: 0, context })
    }
    pub fn reset(&mut self) { self.cache.iter_mut().for_each(|x| *x = None); self.pos = 0; }
    pub fn step(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let t = tokens.len();
        ensure!(t > 0 && self.pos + t <= self.context, "context exhausted");
        if tokens.iter().any(|id| *id as usize >= self.cfg.vocab) { bail!("token outside model vocabulary"); }
        let h = self.cfg.heads; let d = self.cfg.dim / h; let total = self.pos + t;
        let dev = self.embedding.embeddings().device();
        let ids = Tensor::new(tokens, dev)?.unsqueeze(0)?;
        let mut x = self.embedding.forward(&ids)?;
        let cos = self.cos.narrow(0, self.pos, t)?.contiguous()?;
        let sin = self.sin.narrow(0, self.pos, t)?.contiguous()?;
        let mask = if t > 1 {
            let mut values = vec![0f32; t * total];
            for q in 0..t { for k in self.pos + q + 1..total { values[q * total + k] = f32::NEG_INFINITY; } }
            Some(Tensor::from_vec(values, (1, 1, t, total), dev)?)
        } else { None };
        for (i, b) in self.blocks.iter().enumerate() {
            let qkv = b.qkv.forward(&b.n1.forward(&x)?)?.reshape((t, 3, h, d))?;
            let take = |n| -> candle_core::Result<Tensor> { qkv.narrow(1, n, 1)?.squeeze(1)?.transpose(0, 1)?.unsqueeze(0)?.contiguous() };
            let q = candle_nn::rotary_emb::rope_i(&b.qn.forward(&take(0)?)?.contiguous()?, &cos, &sin)?;
            let mut k = candle_nn::rotary_emb::rope_i(&b.kn.forward(&take(1)?)?.contiguous()?, &cos, &sin)?;
            let mut v = take(2)?;
            if let Some((pk, pv)) = &self.cache[i] { k = Tensor::cat(&[pk, &k], 2)?; v = Tensor::cat(&[pv, &v], 2)?; }
            let mut scores = q.matmul(&k.transpose(2, 3)?.contiguous()?)?.affine(1.0 / (d as f64).sqrt(), 0.0)?;
            if let Some(mask) = &mask { scores = scores.broadcast_add(mask)?; }
            let attention = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?;
            let y = attention.transpose(1, 2)?.contiguous()?.reshape((1, t, self.cfg.dim))?;
            x = (&x + b.proj.forward(&y)?)?;
            let mlp = b.up.forward(&b.n2.forward(&x)?)?.relu()?.sqr()?;
            x = (&x + b.down.forward(&mlp)?)?;
            self.cache[i] = Some((k, v));
        }
        self.pos = total;
        let last = self.norm.forward(&x)?.narrow(1, t - 1, 1)?.squeeze(1)?;
        let mut logits = last.matmul(&self.embedding.embeddings().t()?)?;
        if self.cfg.softcap > 0.0 { logits = logits.affine(1.0 / self.cfg.softcap, 0.0)?.tanh()?.affine(self.cfg.softcap, 0.0)?; }
        Ok(logits.squeeze(0)?.to_vec1()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn malformed_config_is_rejected() {
        let cfg = Config {vocab:16,dim:8,heads:3,layers:1,ctx:8,rope_base:10000.,softcap:30.};
        assert!(cfg.validate().is_err());
    }
}
