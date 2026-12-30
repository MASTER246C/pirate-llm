use anyhow::{anyhow, bail, ensure, Result};
use llguidance::{api::TopLevelGrammar, Matcher, ParserFactory};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{path::Path, time::Instant};
use tokenizers::Tokenizer;
use toktrie_hf_tokenizers::ByteTokenizer;
use crate::model::Model;

pub const PERSONA: &str = "Ye be a common sailor aboard a pirate sloop in the Caribbean in the year 1720. Speak plainly in period English. Admit what ye do not know; challenge false premises.";
#[derive(Clone, Deserialize, Serialize)]
pub struct Message { pub role: String, pub content: String }
#[derive(Clone, Deserialize)]
pub struct Options {
    #[serde(default = "temperature")] pub temperature: f64,
    #[serde(default = "top_k")] pub top_k: usize,
    #[serde(default = "prediction")] pub num_predict: usize,
    #[serde(default = "seed")] pub seed: u64,
}
fn temperature() -> f64 { 0.8 } fn top_k() -> usize { 50 } fn prediction() -> usize { 256 } fn seed() -> u64 { 1720 }
impl Default for Options { fn default() -> Self { Self {temperature:temperature(),top_k:top_k(),num_predict:prediction(),seed:seed()} } }
impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.temperature.is_finite() && (0.0..=2.0).contains(&self.temperature), "temperature must be between 0 and 2");
        ensure!((1..=65536).contains(&self.top_k), "top_k must be between 1 and 65536");
        ensure!((1..=2048).contains(&self.num_predict), "num_predict must be between 1 and 2048");
        Ok(())
    }
}
pub struct Engine {
    pub model: Model, tokenizer: Tokenizer, bytes: Vec<Vec<u8>>, factory: ParserFactory,
    eos: u32, specials: Vec<u32>,
}
pub struct Generated { pub text: String, pub reason: &'static str, pub prompt_tokens: usize, pub tokens: usize, pub nanos: u64 }
impl Engine {
    pub fn load(folder: &Path, context: usize) -> Result<Self> {
        let path = folder.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).map_err(|e| anyhow!(e.to_string()))?;
        let eos = tokenizer.token_to_id("<|endoftext|>").ok_or_else(|| anyhow!("missing end-of-text token"))?;
        let mut bt = ByteTokenizer::from_file(&path)?; bt.set_eos_token(eos);
        let bytes = bt.token_bytes(); let env = bt.into_tok_env(None)?;
        let factory = ParserFactory::new_simple(&env)?;
        let model = Model::load(folder, context)?;
        ensure!(tokenizer.get_vocab_size(true) == model.cfg.vocab && bytes.len() == model.cfg.vocab, "tokenizer/model vocabulary mismatch");
        let specials = ["<|system|>","<|user|>","<|pirate|>"].iter().map(|s| tokenizer.token_to_id(s).ok_or_else(||anyhow!("missing role token"))).collect::<Result<Vec<_>>>()?;
        Ok(Self {model,tokenizer,bytes,factory,eos,specials})
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| anyhow!(e.to_string()))?.get_ids().to_vec())
    }
    fn prompt(&self, messages: &[Message]) -> Result<Vec<u32>> {
        ensure!(!messages.is_empty(), "messages cannot be empty");
        let mut ids = Vec::new();
        let nl = self.encode("\n")?;
        for msg in messages {
            let (role, end) = match msg.role.as_str() {
                "system" => (self.specials[0], false), "user" => (self.specials[1], false),
                "assistant" | "pirate" => (self.specials[2], true), _ => bail!("unsupported message role"),
            };
            ids.push(role); ids.extend(self.encode(&msg.content)?);
            if end { ids.push(self.eos); } else { ids.extend(&nl); }
        }
        ids.push(self.specials[2]); Ok(ids)
    }
    pub fn generate<F, C>(&mut self, messages: &[Message], raw: Option<&str>, opts: &Options, format: &Value, mut emit: F, cancelled: C) -> Result<Generated>
    where F: FnMut(&str) -> Result<()>, C: Fn() -> bool {
        opts.validate()?;
        let ids = if let Some(raw) = raw { self.encode(raw)? } else { self.prompt(messages)? };
        ensure!(!ids.is_empty(), "prompt cannot be empty");
        ensure!(ids.len() + opts.num_predict <= self.model.context, "context is full: reduce reply length, shorten the conversation or start a fresh log");
        let schema = match format {
            Value::Null => None,
            Value::String(s) if s == "json" => Some(json!({"type":"object"})),
            Value::Object(_) => Some(format.clone()),
            _ => bail!("format must be 'json' or a JSON schema object"),
        };
        let mut matcher = if let Some(schema) = schema {
            validate_schema_scope(&schema, 0)?;
            let mut m = Matcher::new(self.factory.create_parser(TopLevelGrammar::from_json_schema(schema)));
            if let Some(err) = m.get_error() { bail!("invalid schema: {err}"); }
            ensure!(m.grammar_warnings().is_empty(), "schema contains unsupported constraints");
            Some(m)
        } else { None };
        self.model.reset();
        let start = Instant::now(); let mut logits = Vec::new();
        for chunk in ids.chunks(128) {
            ensure!(!cancelled() && start.elapsed().as_secs() < 120, "generation cancelled or time limit reached");
            logits = self.model.step(chunk)?;
        }
        let mut rng = StdRng::seed_from_u64(opts.seed);
        let mut output = Vec::new(); let mut emitted = 0; let mut tokens = 0; let mut reason = "length";
        for _ in 0..opts.num_predict {
            ensure!(!cancelled() && start.elapsed().as_secs() < 120, "generation cancelled or time limit reached");
            let mask = if let Some(m) = &mut matcher { Some(m.compute_mask_or_eos()?) } else { None };
            for special in &self.specials { logits[*special as usize] = f32::NEG_INFINITY; }
            if let Some(mask) = &mask {
                for (i, v) in logits.iter_mut().enumerate() { if !mask.is_allowed(i as u32) { *v = f32::NEG_INFINITY; } }
            }
            let token = sample(&logits, opts, &mut rng)?;
            if token == self.eos {
                if let Some(m) = &mut matcher { ensure!(m.is_accepting()?, "schema did not reach an accepting state"); }
                reason = "stop"; break;
            }
            if let Some(m) = &mut matcher { m.consume_token(token)?; }
            tokens += 1; output.extend_from_slice(&self.bytes[token as usize]);
            if let Ok(text) = std::str::from_utf8(&output) {
                emit(&text[emitted..])?; emitted = text.len();
            }
            if let Some(m) = &mut matcher {
                if m.is_accepting()? { reason = "stop"; break; }
            }
            if self.model.context <= ids.len() + tokens { break; }
            logits = self.model.step(&[token])?;
        }
        if matcher.is_some() && reason != "stop" { bail!("schema output incomplete at token limit; no valid structured answer returned"); }
        let text = String::from_utf8_lossy(&output).into_owned();
        if emitted < text.len() { emit(&text[emitted..])?; }
        if matcher.is_some() { let _: Value = serde_json::from_str(&text)?; }
        Ok(Generated {text,reason,prompt_tokens:ids.len(),tokens,nanos:start.elapsed().as_nanos().min(u64::MAX as u128) as u64})
    }
}
fn validate_schema_scope(value: &Value, depth: usize) -> Result<()> {
    ensure!(depth <= 32, "schema nesting exceeds limit");
    match value {
        Value::Object(map) => { if let Some(reference) = map.get("$ref").and_then(Value::as_str) { ensure!(reference.starts_with('#'), "external schema references are unsupported"); } for v in map.values(){validate_schema_scope(v,depth+1)?;} }
        Value::Array(items) => {for v in items {validate_schema_scope(v,depth+1)?;}}
        _ => {}
    } Ok(())
}
fn sample(logits: &[f32], opts: &Options, rng: &mut StdRng) -> Result<u32> {
    let mut ranked: Vec<_> = logits.iter().copied().enumerate().filter(|(_,v)|v.is_finite()).collect();
    ensure!(!ranked.is_empty(), "no valid token is available");
    ranked.sort_unstable_by(|a,b|b.1.total_cmp(&a.1)); ranked.truncate(opts.top_k.min(ranked.len()));
    if opts.temperature == 0.0 { return Ok(ranked[0].0 as u32); }
    let max = ranked[0].1 as f64;
    let weights: Vec<_> = ranked.iter().map(|(_,v)|((*v as f64-max)/opts.temperature).exp()).collect();
    let mut target = rng.random::<f64>() * weights.iter().sum::<f64>();
    for ((i,_),w) in ranked.iter().zip(weights) { target -= w; if target <= 0.0 {return Ok(*i as u32);} }
    Ok(ranked.last().unwrap().0 as u32)
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn greedy_respects_mask_and_seed() { let opts=Options{temperature:0.,..Default::default()}; let mut rng=StdRng::seed_from_u64(0); assert_eq!(sample(&[f32::NEG_INFINITY,2.,1.],&opts,&mut rng).unwrap(),1); }
    #[test] fn empty_mask_fails_closed() {assert!(sample(&[f32::NEG_INFINITY],&Options::default(),&mut StdRng::seed_from_u64(0)).is_err());}
    #[test] fn invalid_options_fail() {assert!(Options{num_predict:0,..Default::default()}.validate().is_err());assert!(Options{temperature:f64::NAN,..Default::default()}.validate().is_err());}
    #[test] fn remote_schema_ref_is_rejected() {assert!(validate_schema_scope(&json!({"$ref":"https://example.org/schema"}),0).is_err());}
}
