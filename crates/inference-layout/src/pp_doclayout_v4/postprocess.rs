use inference_tensor::{DType, Result, Tensor};

use super::order::{OrderScores, decode_reading_order};
use crate::pp_doclayout_v3::{LayoutDetection, PostprocessArgs};

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

/// One image's raw outputs (`logits: (q, c)`, `quads: (q, 10)`, `relative`/`successor: (q, q)`) as detections in reading
/// order, as transformers' `PPDocLayoutV4ImageProcessor.post_process_object_detection` gives them: a query may appear
/// under several labels, which share its rank.
pub fn postprocess(
    logits: &Tensor,
    quads: &Tensor,
    relative: &Tensor,
    successor: &Tensor,
    args: &PostprocessArgs<'_>,
) -> Result<Vec<LayoutDetection>> {
    let logits = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let quads = quads.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let q = logits.len();
    let c = logits.first().map_or(0, Vec::len);
    let mut flat: Vec<(f32, usize)> = logits
        .iter()
        .flatten()
        .enumerate()
        .map(|(i, &l)| (sigmoid(l), i))
        .collect();
    flat.sort_by(|a, b| b.0.total_cmp(&a.0));
    flat.truncate(q);
    flat.retain(|(score, _)| *score >= args.threshold);

    // the kept queries, ascending as torch.unique gives them, and their pairwise scores
    let mut queries: Vec<usize> = flat.iter().map(|&(_, i)| i / c).collect();
    queries.sort_unstable();
    queries.dedup();
    let n = queries.len();
    let relative = relative.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let successor = successor.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let sub = |m: &[Vec<f32>]| -> Vec<f32> {
        queries
            .iter()
            .flat_map(|&i| queries.iter().map(move |&j| (i, j)))
            .map(|(i, j)| m[i][j])
            .collect()
    };
    let (relative, successor) = (sub(&relative), sub(&successor));
    let ranks = decode_reading_order(&OrderScores {
        n,
        relative: &relative,
        successor: &successor,
    });

    let (w, h) = (args.orig_size.0 as f32, args.orig_size.1 as f32);
    let mut kept: Vec<(usize, LayoutDetection)> = flat
        .into_iter()
        .map(|(score, i)| {
            let (qi, class_id) = (i / c, i % c);
            let quad = &quads[qi];
            let polygon: Vec<[f32; 2]> = (0..4)
                .map(|k| {
                    // as the reference rounds: centre + (offset - 0.5), then the image size
                    [
                        (quad[0] + (quad[2 + 2 * k] - 0.5)) * w,
                        (quad[1] + (quad[3 + 2 * k] - 0.5)) * h,
                    ]
                })
                .collect();
            let (xs, ys) = (polygon.iter().map(|p| p[0]), polygon.iter().map(|p| p[1]));
            let bbox = [
                xs.clone().fold(f32::INFINITY, f32::min),
                ys.clone().fold(f32::INFINITY, f32::min),
                xs.fold(f32::NEG_INFINITY, f32::max),
                ys.fold(f32::NEG_INFINITY, f32::max),
            ];
            let rank = ranks[queries.binary_search(&qi).expect("a kept query")];
            let det = LayoutDetection {
                class_id,
                label: args.labels[class_id].clone(),
                score,
                bbox,
                reading_order: 0,
                polygon,
                query: qi,
            };
            (rank, det)
        })
        .collect();
    // stable: a query's labels keep their score order
    kept.sort_by_key(|(rank, _)| *rank);
    Ok(kept
        .into_iter()
        .enumerate()
        .map(|(i, (_, mut d))| {
            d.reading_order = i;
            d
        })
        .collect())
}
