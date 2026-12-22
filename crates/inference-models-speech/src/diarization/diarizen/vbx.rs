//! Host-side powerset decoding and VBx clustering for DiariZen:
//! - Powerset decoding (1 silence + N singles + C(N,2) pairs) with optional median filtering.
//! - Centroid-linkage AHC initialization on L2-normalized embeddings.
//! - Optional LDA + PLDA x-vector transform (`plda/`).
//! - Variational Bayes HMM clustering refinement (`Fa`, `Fb`, `max_iters`).

use crate::diarization::diarizen::config::VbxConfig;

/// Enumerates the powerset speaker subsets for `num_speakers` (up to `max_overlap <= 2`).
pub fn powerset_subsets(num_speakers: usize, max_overlap: usize) -> Vec<Vec<usize>> {
    let mut subsets = vec![Vec::new()]; // class 0 = silence
    if max_overlap >= 1 {
        for s in 0..num_speakers {
            subsets.push(vec![s]);
        }
    }
    if max_overlap >= 2 {
        for i in 0..num_speakers {
            for j in (i + 1)..num_speakers {
                subsets.push(vec![i, j]);
            }
        }
    }
    subsets
}

/// Converts powerset probabilities `[frames][num_classes]` to per-speaker soft activity
/// `[frames][num_speakers]` by summing probabilities of subsets containing each speaker,
/// then applies a median filter of width `median_width` along time.
pub fn decode_powerset(
    probs: &[Vec<f32>],
    num_speakers: usize,
    max_overlap: usize,
    median_width: usize,
) -> Vec<Vec<f32>> {
    let subsets = powerset_subsets(num_speakers, max_overlap);
    let frames = probs.len();
    let mut activity = vec![vec![0.0_f32; num_speakers]; frames];
    for (t, row) in probs.iter().enumerate() {
        for (c, &p) in row.iter().enumerate() {
            if let Some(members) = subsets.get(c) {
                for &s in members {
                    activity[t][s] += p;
                }
            }
        }
    }
    if median_width >= 3 {
        let half = median_width / 2;
        let orig = activity.clone();
        let mut window = Vec::with_capacity(median_width);
        for s in 0..num_speakers {
            for (t, act_row) in activity.iter_mut().enumerate().take(frames) {
                window.clear();
                let lo = t.saturating_sub(half);
                let hi = (t + half + 1).min(frames);
                for frame in orig.iter().take(hi).skip(lo) {
                    window.push(frame[s]);
                }
                window.sort_by(f32::total_cmp);
                act_row[s] = window[window.len() / 2];
            }
        }
    }
    activity
}

/// Optional LDA + PLDA transform parameters loaded from `plda/`.
#[derive(Debug, Clone)]
pub struct PldaTransform {
    pub mean1: Vec<f64>,
    pub mean2: Vec<f64>,
    /// Row-major `[raw_dim][lda_dim]` projection matrix.
    pub lda: Vec<Vec<f64>>,
    pub plda_mu: Vec<f64>,
    /// Row-major `[lda_dim][lda_dim]` whitening/diagonalization matrix.
    pub plda_tr: Vec<Vec<f64>>,
    /// Eigenvalues `Phi` of length `lda_dim`.
    pub plda_psi: Vec<f64>,
}

impl PldaTransform {
    /// Applies DiariZen's x-vector transform:
    /// `xvec = sqrt(lda_dim) * l2norm(lda.T @ (sqrt(raw_dim) * l2norm(raw - mean1)) - mean2)`
    /// followed by PLDA projection `(xvec - plda_mu) @ plda_tr.T`.
    pub fn transform(&self, raw: &[f32]) -> Vec<f64> {
        let raw_dim = raw.len();
        #[allow(clippy::cast_precision_loss)]
        let s_raw = (raw_dim as f64).sqrt();
        let mut centered: Vec<f64> = raw
            .iter()
            .enumerate()
            .map(|(i, &v)| f64::from(v) - self.mean1.get(i).copied().unwrap_or(0.0))
            .collect();
        l2_norm_in_place(&mut centered);
        for v in &mut centered {
            *v *= s_raw;
        }

        let lda_dim = self.mean2.len();
        let mut proj = vec![0.0_f64; lda_dim];
        for (k, p) in proj.iter_mut().enumerate() {
            let mut acc = -self.mean2[k];
            for (i, row) in self.lda.iter().enumerate() {
                acc += row.get(k).copied().unwrap_or(0.0) * centered.get(i).copied().unwrap_or(0.0);
            }
            *p = acc;
        }
        l2_norm_in_place(&mut proj);
        #[allow(clippy::cast_precision_loss)]
        let s_lda = (lda_dim as f64).sqrt();
        for v in &mut proj {
            *v *= s_lda;
        }

        // PLDA projection: (xvec - plda_mu) @ plda_tr.T
        let mut out = vec![0.0_f64; self.plda_tr.len()];
        for (i, tr_row) in self.plda_tr.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (j, &tv) in tr_row.iter().enumerate() {
                let xj = proj.get(j).copied().unwrap_or(0.0)
                    - self.plda_mu.get(j).copied().unwrap_or(0.0);
                acc += xj * tv;
            }
            out[i] = acc;
        }
        out
    }
}

/// Clusters speaker embeddings into global speaker IDs (`0..K`) using centroid-linkage
/// AHC initialization followed by variational Bayes refinement.
pub fn cluster_vbx(
    embeddings: &[Vec<f32>],
    cfg: &VbxConfig,
    plda: Option<&PldaTransform>,
) -> Vec<usize> {
    let n = embeddings.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    // L2-normalized raw embeddings for centroid AHC init.
    let mut normed: Vec<Vec<f64>> = embeddings
        .iter()
        .map(|e| {
            let mut v: Vec<f64> = e.iter().map(|&x| f64::from(x)).collect();
            l2_norm_in_place(&mut v);
            v
        })
        .collect();

    // Agglomerative centroid clustering.
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    while clusters.len() > cfg.min_speakers.max(1) {
        let mut best_pair = (0usize, 1usize);
        let mut best_dist = f64::INFINITY;
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let d = cosine_distance(&normed[i], &normed[j]);
                if d < best_dist {
                    best_dist = d;
                    best_pair = (i, j);
                }
            }
        }
        if best_dist > cfg.ahc_threshold && clusters.len() <= cfg.max_speakers {
            break;
        }
        let (a, b) = best_pair;
        let b_members = clusters.remove(b);
        normed.remove(b);
        clusters[a].extend(b_members);
        let dim = embeddings[0].len();
        let mut centroid = vec![0.0_f64; dim];
        for &m in &clusters[a] {
            for (d, &val) in embeddings[m].iter().enumerate() {
                centroid[d] += f64::from(val);
            }
        }
        l2_norm_in_place(&mut centroid);
        normed[a] = centroid;
    }

    let k = clusters.len().max(1);
    let mut labels = vec![0usize; n];
    for (cid, members) in clusters.iter().enumerate() {
        for &m in members {
            labels[m] = cid;
        }
    }

    // VBx iterative refinement in PLDA (or L2-normed) space.
    let feats: Vec<Vec<f64>> = if let Some(tr) = plda {
        embeddings.iter().map(|e| tr.transform(e)).collect()
    } else {
        embeddings
            .iter()
            .map(|e| {
                let mut v: Vec<f64> = e.iter().map(|&x| f64::from(x)).collect();
                l2_norm_in_place(&mut v);
                v
            })
            .collect()
    };
    let dim = feats[0].len();
    let mut q = vec![vec![0.0_f64; k]; n];
    for (i, &cid) in labels.iter().enumerate() {
        q[i][cid] = 1.0;
    }

    let mut pi = vec![1.0_f64; k];
    for _ in 0..cfg.max_iters {
        let mut nk = vec![0.0_f64; k];
        let mut sum_x = vec![vec![0.0_f64; dim]; k];
        for i in 0..n {
            for c in 0..k {
                let w = q[i][c];
                nk[c] += w;
                for d in 0..dim {
                    sum_x[c][d] += w * feats[i][d];
                }
            }
        }
        let total_n: f64 = nk.iter().sum::<f64>().max(1e-8);
        for c in 0..k {
            pi[c] = (nk[c] / total_n).max(1e-6);
        }

        // Compute diagonal VB posterior mean per cluster using Fa/Fb scaling.
        let mut means = vec![vec![0.0_f64; dim]; k];
        for c in 0..k {
            for d in 0..dim {
                let phi = plda
                    .and_then(|tr| tr.plda_psi.get(d).copied())
                    .unwrap_or(1.0)
                    .max(1e-6);
                let denom = cfg.fb * nk[c] * phi + 1.0;
                means[c][d] = cfg.fb * sum_x[c][d] * phi.sqrt() / denom;
            }
        }

        // Update responsibilities q[i][c].
        let mut changed = false;
        for i in 0..n {
            let mut log_q = vec![0.0_f64; k];
            let mut max_l = f64::NEG_INFINITY;
            for c in 0..k {
                let mut dot = 0.0_f64;
                for d in 0..dim {
                    dot += feats[i][d] * means[c][d];
                }
                let l = pi[c].ln() + cfg.fa * dot;
                log_q[c] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_exp = 0.0_f64;
            for l in &mut log_q {
                *l = (*l - max_l).exp();
                sum_exp += *l;
            }
            let mut best_c = 0usize;
            let mut best_p = -1.0_f64;
            for c in 0..k {
                let p = log_q[c] / sum_exp.max(1e-12);
                q[i][c] = p;
                if p > best_p {
                    best_p = p;
                    best_c = c;
                }
            }
            if best_c != labels[i] {
                labels[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Compact cluster IDs to contiguous 0..M.
    let mut remap = std::collections::HashMap::new();
    let mut next_id = 0usize;
    labels
        .into_iter()
        .map(|l| {
            *remap.entry(l).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            })
        })
        .collect()
}

fn l2_norm_in_place(v: &mut [f64]) {
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn cosine_distance(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
    (1.0 - dot).clamp(0.0, 2.0)
}
