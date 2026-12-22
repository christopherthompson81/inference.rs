//! `AlignmentStreamAnalyzer`: monitors text-to-speech attention weights during T3
//! decoding and forces EOS on false starts, long tails after the text is covered,
//! or stalled repetition.

/// Streaming alignment guard for autoregressive speech token generation.
#[derive(Debug, Clone)]
pub struct AlignmentStreamAnalyzer {
    text_len: usize,
    last_text_pos: usize,
    stalled_steps: usize,
    tail_steps: usize,
    recent_tokens: Vec<u32>,
    completed: bool,
}

impl AlignmentStreamAnalyzer {
    pub fn new(text_len: usize) -> Self {
        Self {
            text_len: text_len.max(1),
            last_text_pos: 0,
            stalled_steps: 0,
            tail_steps: 0,
            recent_tokens: Vec::new(),
            completed: false,
        }
    }

    /// Feeds the latest speech-to-text attention row (length >= `text_len`) and the
    /// sampled speech token. Returns `true` when generation should stop (force EOS).
    pub fn step(&mut self, text_attn_weights: &[f32], token: u32) -> bool {
        if self.completed {
            return true;
        }
        let slice = &text_attn_weights[..self.text_len.min(text_attn_weights.len())];
        let mut best_pos = 0usize;
        let mut best_w = f32::NEG_INFINITY;
        for (i, &w) in slice.iter().enumerate() {
            if w > best_w {
                best_w = w;
                best_pos = i;
            }
        }

        if best_pos > self.last_text_pos {
            self.last_text_pos = best_pos;
            self.stalled_steps = 0;
        } else {
            self.stalled_steps += 1;
        }

        // Long tail after the text span is covered.
        let near_end = best_pos + 1 >= self.text_len;
        if near_end {
            self.tail_steps += 1;
        } else {
            self.tail_steps = 0;
        }

        // Same-token repetition run detection.
        self.recent_tokens.push(token);
        let rep_run = self
            .recent_tokens
            .iter()
            .rev()
            .take_while(|&&t| t == token)
            .count();

        let long_tail = self.tail_steps >= 12;
        let stalled_rep = rep_run >= 8 && self.stalled_steps >= 8;
        if long_tail || stalled_rep {
            self.completed = true;
            return true;
        }
        false
    }

    pub fn last_text_pos(&self) -> usize {
        self.last_text_pos
    }

    pub fn is_completed(&self) -> bool {
        self.completed
    }
}
