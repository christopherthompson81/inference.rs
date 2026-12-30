//! How a frame's codes are drawn.

use crate::fish_s2::Uniform;

/// How the codes are drawn: the first of a frame by the language model, the others by the tower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drama3Sampling {
    /// 0 takes the likeliest.
    pub temperature: f32,
    pub top_p: f32,
    /// These stand in when the draw is one of the last [`Drama3Sampling::remembered`] first codes.
    pub repeat_top_p: f32,
    pub repeat_top_k: usize,
    pub remembered: usize,
    pub rest_top_p: f32,
    pub rest_top_k: usize,
    /// Caps the 46 ms frames, below the length the text allows.
    pub max_frames: usize,
}

impl Default for Drama3Sampling {
    // llama.cpp's
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.9,
            repeat_top_p: 0.95,
            repeat_top_k: 30,
            remembered: 16,
            rest_top_p: 0.9,
            rest_top_k: 30,
            max_frames: 32768,
        }
    }
}

// the likeliest `most` of `logits`, best first
fn ranked(logits: &[f32], most: usize) -> Vec<(u32, f32)> {
    let mut ranked = (0u32..).zip(logits.iter().copied()).collect::<Vec<_>>();
    let by_likelihood = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
    if most < ranked.len() {
        ranked.select_nth_unstable_by(most, by_likelihood);
        ranked.truncate(most);
    }
    ranked.sort_unstable_by(by_likelihood);
    ranked
}

// `top_p` is of every logit's mass, whatever `top_k` leaves, and the one that crosses it is kept
fn draw(logits: &[f32], top_k: Option<usize>, top_p: f32, uniform: Uniform) -> u32 {
    let ranked = ranked(logits, top_k.unwrap_or(logits.len()));
    let best = ranked[0].1;
    let mass = |&logit: &f32| f64::from(logit - best).exp();
    let limit = f64::from(top_p) * logits.iter().map(mass).sum::<f64>();
    let mut sum = 0.0;
    let kept = ranked
        .iter()
        .map(|(code, logit)| (*code, mass(logit)))
        .take_while(|(_, mass)| {
            let within = sum <= limit;
            sum += mass;
            within
        })
        .collect::<Vec<_>>();
    let mut left = uniform() * kept.iter().map(|(_, mass)| mass).sum::<f64>();
    let crossed = kept.iter().find(|(_, mass)| {
        left -= mass;
        left <= 0.0
    });
    crossed.unwrap_or(&kept[kept.len() - 1]).0
}

/// The first code of the next frame, or none at the end; `spoken` are those before it. `logits` are the end's and then
/// every code's, of which the model never says the first.
pub fn next_code(
    logits: &[f32],
    spoken: &[u32],
    sampling: &Drama3Sampling,
    uniform: Uniform,
) -> Option<u32> {
    let temperature = if sampling.temperature > 0.0 {
        sampling.temperature
    } else {
        1.0
    };
    // the end stands where the code never said does
    let mut candidates = logits[1..]
        .iter()
        .map(|logit| logit / temperature)
        .collect::<Vec<_>>();
    candidates[0] = logits[0] / temperature;
    let greedy = sampling.temperature <= 0.0;
    let mut code = draw(
        &candidates,
        greedy.then_some(1),
        sampling.top_p,
        &mut *uniform,
    );
    let recent = &spoken[spoken.len().saturating_sub(sampling.remembered)..];
    if !greedy && code != 0 && recent.contains(&code) {
        code = draw(
            &candidates,
            Some(sampling.repeat_top_k),
            sampling.repeat_top_p,
            uniform,
        );
    }
    (code != 0).then_some(code)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mass = logits
        .iter()
        .map(|logit| (logit - best).exp())
        .collect::<Vec<_>>();
    let sum = mass.iter().copied().map(f64::from).sum::<f64>();
    #[allow(clippy::cast_possible_truncation)]
    let scale = (1.0 / sum) as f32;
    mass.into_iter().map(|p| p * scale).collect()
}

impl Drama3Sampling {
    /// A later code of a frame: the likeliest few, of those what `rest_top_p` covers, the one that crosses it kept.
    pub fn rest(&self, logits: &[f32], uniform: Uniform) -> u32 {
        if self.temperature <= 0.0 {
            return ranked(logits, 1)[0].0;
        }
        let ranked = ranked(logits, self.rest_top_k.clamp(1, logits.len()));
        let tempered = ranked
            .iter()
            .map(|(_, logit)| logit / self.temperature)
            .collect::<Vec<_>>();
        let mut sum = 0.0;
        let crossing = softmax(&tempered).iter().position(|p| {
            sum += p;
            sum >= self.rest_top_p
        });
        let kept = crossing.map_or(ranked.len(), |at| at + 1);
        #[allow(clippy::cast_possible_truncation)]
        let point = uniform() as f32;
        let mut sum = 0.0;
        let picked = softmax(&tempered[..kept]).iter().position(|p| {
            sum += p;
            sum > point
        });
        ranked[picked.unwrap_or(kept - 1)].0
    }
}
