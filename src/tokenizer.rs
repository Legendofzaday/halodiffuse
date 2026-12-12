use crate::engine::{TEXT_PAD_ID, TEXT_TOKENS};
use tokenizers::Tokenizer;
static TOKENIZER_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokenizer.json"));
pub struct PromptTokenizer(Tokenizer);
impl PromptTokenizer {
    pub fn new() -> Option<Self> {
        Tokenizer::from_bytes(TOKENIZER_BYTES).ok().map(Self)
    }
    pub fn encode(&self, prompt: &str) -> ([u32; TEXT_TOKENS], u32) {
        let formatted = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let mut ids = [TEXT_PAD_ID; TEXT_TOKENS];
        let Ok(enc) = self.0.encode(formatted, false) else {
            return (ids, 0);
        };
        let raw = enc.get_ids();
        let valid = raw.len().min(TEXT_TOKENS);
        ids[..valid].copy_from_slice(&raw[..valid]);
        (ids, valid as u32)
    }
}
