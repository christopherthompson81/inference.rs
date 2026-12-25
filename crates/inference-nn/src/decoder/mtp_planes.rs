//! The rotary planes of an MTP head's rows when a token's position is not its index: an image's tokens turn by frame,
//! row and column, and the text after it counts on from fewer positions than it has tokens.

use std::{collections::HashMap, sync::Arc, sync::Mutex, sync::PoisonError};

use inference_tensor::{DType, Device, Result, Tensor};

const PLANES: usize = 3;

/// A model's rotary tables over positions in three planes.
pub trait PlaneTables: Send + Sync {
    /// `(cos, sin)` with a row for each column of the `[planes, rows]` F32 `positions`.
    fn tables(&self, positions: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)>;
}

/// A sequence's rows from `start` on; those past the last count up from it in every plane.
struct Known {
    start: usize,
    rows: Vec<[i64; PLANES]>,
}

impl Known {
    #[allow(clippy::cast_possible_wrap)]
    fn at(&self, position: usize) -> [i64; PLANES] {
        let row = position.saturating_sub(self.start);
        self.rows.get(row).copied().unwrap_or_else(|| {
            let last = self.rows.len() - 1;
            self.rows[last].map(|plane| plane + (row - last) as i64)
        })
    }
}

pub(super) struct RowPlanes {
    rope: Arc<dyn PlaneTables>,
    // the last prompt step's, `[planes][batch][row]`
    step: Mutex<Option<Vec<Vec<Vec<i64>>>>>,
    known: Mutex<HashMap<usize, Known>>,
}

impl RowPlanes {
    pub(super) fn new(rope: Arc<dyn PlaneTables>) -> Self {
        Self {
            rope,
            step: Mutex::new(None),
            known: Mutex::new(HashMap::new()),
        }
    }

    pub(super) fn record(&self, planes: Option<&Tensor>) -> Result<()> {
        let planes = planes
            .map(|planes| planes.to_dtype(DType::I64)?.to_vec3::<i64>())
            .transpose()?;
        *self.step.lock().unwrap_or_else(PoisonError::into_inner) = planes;
        Ok(())
    }

    /// Takes the step's rows of a sequence whose prompt chunk is `start..end`.
    pub(super) fn read_chunk(&self, seq_id: usize, batch_idx: usize, start: usize, end: usize) {
        let step = self.step.lock().unwrap_or_else(PoisonError::into_inner);
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(planes) = step.as_ref() else {
            known.remove(&seq_id);
            return;
        };
        let rows = (0..end - start).map(|row| std::array::from_fn(|p| planes[p][batch_idx][row]));
        // the chunk before left its last row for this one
        let tail = (start > 0).then(|| known.get(&seq_id)).flatten();
        let tail = tail.map(|known| known.at(start - 1));
        let known_rows = Known {
            start: start - usize::from(tail.is_some()),
            rows: tail.into_iter().chain(rows).collect(),
        };
        known.insert(seq_id, known_rows);
    }

    /// The tables of `(sequence, position)` rows, or none where every row turns by its index.
    #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
    pub(super) fn tables(
        &self,
        rows: impl Iterator<Item = (usize, usize)>,
        dtype: DType,
        device: &Device,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let mut moved = false;
        let planes = rows
            .map(|(seq_id, position)| {
                let index = [position as i64; PLANES];
                let planes = known.get(&seq_id).map_or(index, |known| known.at(position));
                moved |= planes != index;
                planes
            })
            .collect::<Vec<_>>();
        if !moved {
            return Ok(None);
        }
        let positions = (0..PLANES)
            .flat_map(|plane| planes.iter().map(move |row| row[plane] as f32))
            .collect::<Vec<_>>();
        let positions = Tensor::from_vec(positions, (PLANES, planes.len()), device)?;
        self.rope.tables(&positions, dtype).map(Some)
    }

    pub(super) fn release(&self, seq_ids: &[usize]) {
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        known.retain(|seq_id, _| !seq_ids.contains(seq_id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Positions;

    impl PlaneTables for Positions {
        fn tables(&self, positions: &Tensor, _dtype: DType) -> Result<(Tensor, Tensor)> {
            Ok((positions.clone(), positions.clone()))
        }
    }

    fn at(planes: &RowPlanes, rows: &[(usize, usize)]) -> Option<Vec<Vec<f32>>> {
        let tables = planes.tables(rows.iter().copied(), DType::F32, &Device::Cpu);
        tables.unwrap().map(|(cos, _)| cos.to_vec2().unwrap())
    }

    #[test]
    fn rows_after_an_image_count_on_from_its_frame() {
        let planes = RowPlanes::new(Arc::new(Positions));
        let step = |rows: [[i64; 3]; 3]| Tensor::new(&rows, &Device::Cpu).unwrap();
        // a token, then an image of two columns split over two chunks, then text
        let first = step([[0, 1, 1], [0, 1, 1], [0, 1, 2]])
            .unsqueeze(1)
            .unwrap();
        planes.record(Some(&first)).unwrap();
        planes.read_chunk(7, 0, 0, 3);
        let second = step([[1, 2, 3], [2, 2, 3], [1, 2, 3]])
            .unsqueeze(1)
            .unwrap();
        planes.record(Some(&second)).unwrap();
        planes.read_chunk(7, 0, 3, 6);
        // the row before the chunk, one of the image, the last of the text and two drafts past it
        let rows = [(7, 2), (7, 3), (7, 5), (7, 6), (7, 7)];
        let expected = vec![
            vec![1., 1., 3., 4., 5.],
            vec![1., 2., 3., 4., 5.],
            vec![2., 1., 3., 4., 5.],
        ];
        assert_eq!(at(&planes, &rows), Some(expected));
        // a sequence without an image turns by index, also beside one with
        assert_eq!(at(&planes, &[(8, 4)]), None);
        assert_eq!(at(&planes, &[(8, 4), (7, 6)]).unwrap()[0], [4., 4.]);
        planes.release(&[7]);
        assert_eq!(at(&planes, &[(7, 6)]), None);
    }
}
