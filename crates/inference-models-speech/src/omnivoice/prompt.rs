//! Prompt layout builder for OmniVoice synthesis, cloning, and voice design.

/// Encoded prompt ready for the bidirectional OmniVoice denoiser.
#[derive(Debug, Clone)]
pub struct OmniVoicePrompt {
    /// `[num_codebooks, seq_len]` token ids: text positions hold identical text token ids
    /// across codebooks; audio positions hold per-codebook ids (or `audio_mask_id`).
    pub input_ids: Vec<Vec<u32>>,
    /// `[seq_len]` mask: `true` for audio positions, `false` for text positions.
    pub audio_mask: Vec<bool>,
    /// Start index (inclusive) of the masked target audio span within `seq_len`.
    pub target_start: usize,
    /// Number of target audio frames to denoise.
    pub target_frames: usize,
}

/// Optional conditioning strings attached to a synthesis request.
#[derive(Debug, Clone, Default)]
pub struct OmniVoiceRequest<'a> {
    pub text: &'a str,
    pub language: Option<&'a str>,
    pub instructions: Option<&'a str>,
    pub ref_text: Option<&'a str>,
    /// Reference codec tokens shaped `[num_codebooks][ref_frames]`.
    pub ref_codes: Option<&'a [Vec<u32>]>,
    pub target_frames: usize,
}

/// Builds the text prefix (style/language/voice-design tags) used by OmniVoice.
pub fn format_prompt_text(req: &OmniVoiceRequest<'_>) -> String {
    let mut parts = Vec::new();
    if let Some(lang) = req.language.filter(|s| !s.trim().is_empty()) {
        parts.push(format!("<|lang:{lang}|>"));
    }
    if let Some(inst) = req.instructions.filter(|s| !s.trim().is_empty()) {
        parts.push(format!("<|style:{inst}|>"));
    }
    if let Some(rt) = req.ref_text.filter(|s| !s.trim().is_empty()) {
        parts.push(rt.trim().to_string());
    }
    parts.push(req.text.trim().to_string());
    parts.join(" ")
}

/// Simple byte-level fallback tokenizer (maps UTF-8 bytes into `[1, vocab_size)`),
/// used when no external tokenizer is supplied (and in unit tests).
pub fn encode_text_ids(text: &str, vocab_size: usize) -> Vec<u32> {
    let cap = vocab_size.saturating_sub(1).max(1);
    #[allow(clippy::cast_possible_truncation)]
    let out: Vec<u32> = text
        .bytes()
        .map(|b| (usize::from(b) % cap + 1) as u32)
        .collect();
    if out.is_empty() { vec![1] } else { out }
}

/// Assembles the conditional and unconditional prompts for CFG masked-diffusion sampling.
pub fn build_prompt(
    text_ids: &[u32],
    ref_codes: Option<&[Vec<u32>]>,
    target_frames: usize,
    num_codebooks: usize,
    audio_mask_id: u32,
) -> OmniVoicePrompt {
    let ref_len = ref_codes
        .filter(|c| c.len() == num_codebooks)
        .map_or(0, |c| c[0].len());
    let total_len = text_ids.len() + ref_len + target_frames;
    let mut input_ids = vec![Vec::with_capacity(total_len); num_codebooks];
    let mut audio_mask = Vec::with_capacity(total_len);

    // 1. Text tokens (replicated across codebooks; ignored on audio_mask == false).
    for &tid in text_ids {
        for row in &mut input_ids {
            row.push(tid);
        }
        audio_mask.push(false);
    }

    // 2. Optional reference audio codes (clone mode).
    if let Some(codes) = ref_codes.filter(|c| c.len() == num_codebooks) {
        for (cb, row) in input_ids.iter_mut().enumerate() {
            row.extend(codes[cb].iter().copied().take(ref_len));
        }
        audio_mask.resize(audio_mask.len() + ref_len, true);
    }

    // 3. Target masked audio span.
    let target_start = audio_mask.len();
    for _ in 0..target_frames {
        for row in &mut input_ids {
            row.push(audio_mask_id);
        }
        audio_mask.push(true);
    }

    OmniVoicePrompt {
        input_ids,
        audio_mask,
        target_start,
        target_frames,
    }
}
