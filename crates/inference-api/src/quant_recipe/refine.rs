use std::path::{Path, PathBuf};

use itertools::Itertools;
use tracing::info;

use super::workshop::{Scoring, Workshop};
use super::{Recipe, mean, paired, write_json};
use crate::gguf_requantize::RequantizeInputs;

// how many standard errors a change must beat to be more than the noise of which near-tie routes flip
const NOISE_ERRORS: f64 = 2.0;

#[derive(Debug, Clone)]
pub struct RefineConfig {
    pub max_bytes: u64,
    /// Rounds at most, those of a resumed run not counted.
    pub rounds: usize,
    /// Up and down moves measured together when no single move helps.
    pub pairs: usize,
    /// Written after every round, what a stopped run resumes from.
    pub state: PathBuf,
}

/// One move a round measured.
#[derive(Debug, Clone, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct Measured {
    pub name: String,
    pub delta_bytes: i64,
    /// The mean change in KL divergence over the bases' chunks, and its standard error.
    pub delta: f64,
    pub error: f64,
}

impl Measured {
    fn helps(&self) -> bool {
        self.delta + NOISE_ERRORS * self.error < 0.0
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct Round {
    pub bytes: u64,
    pub kld: f64,
    pub moves: Vec<Measured>,
    pub taken: Option<String>,
}

/// A refinement as far as it went: the recipe its next round starts from.
#[derive(Debug, Clone, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct RefineState {
    pub recipe: Recipe,
    /// What the recipe is built from and scored against, which a resumed run must share.
    pub inputs: String,
    #[serde(default)]
    pub rounds: Vec<Round>,
    /// No move beat the noise within the size.
    #[serde(default)]
    pub settled: bool,
}

pub enum RefineStart {
    Recipe(Recipe),
    /// An earlier run's state, from [`RefineConfig::state`]'s file.
    Resume(RefineState),
}

impl RefineState {
    pub fn read(path: &Path) -> anyhow::Result<Self> {
        super::read_json(path)
    }
}

// groups at other types than the recipe's
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Move {
    pub name: String,
    pub to: Vec<(usize, String)>,
}

pub(super) struct Trial {
    pub delta_bytes: i64,
    pub chunks: Vec<f64>,
}

// what builds a recipe and scores moves from it
pub(super) trait Trials {
    /// Builds `recipe`, whose `moves` are scored next, and returns its size.
    async fn build(&mut self, recipe: &Recipe, moves: &[Move]) -> anyhow::Result<u64>;
    /// The built recipe's per-chunk KL divergences, and each move's.
    async fn score(&mut self, moves: &[Move]) -> anyhow::Result<(Vec<f64>, Vec<Trial>)>;
}

/// Moves a recipe's groups along their ladders a step at a time, each step priced in the recipe as it stands and taken
/// when its change in KL divergence beats the noise and the model still fits (over the size, the step down that costs
/// least a byte), until none is or the rounds run out. Once settled, the work directory's `recipe.gguf` is its model.
pub async fn refine(
    inputs: &RequantizeInputs,
    scoring: &Scoring,
    start: RefineStart,
    config: &RefineConfig,
) -> anyhow::Result<RefineState> {
    let built_from = scoring.identity(inputs)?;
    let resumed = matches!(start, RefineStart::Resume(_));
    let state = match start {
        RefineStart::Resume(state) if state.inputs != built_from => anyhow::bail!(
            "the run to resume was over other inputs: {}, not {built_from}",
            state.inputs
        ),
        RefineStart::Resume(state) => RefineState {
            settled: false,
            ..state
        },
        RefineStart::Recipe(recipe) => RefineState {
            recipe,
            inputs: built_from,
            rounds: Vec::new(),
            settled: false,
        },
    };
    state.recipe.check()?;
    let mut workshop = Workshop::new(inputs, scoring, &state.recipe, resumed)?;
    let state = run(&mut workshop, state, config).await?;
    workshop.keep_overlays(&[])?;
    Ok(state)
}

async fn run(
    trials: &mut impl Trials,
    mut state: RefineState,
    config: &RefineConfig,
) -> anyhow::Result<RefineState> {
    for _ in 0..config.rounds {
        let moves = steps(&state.recipe);
        let bytes = trials.build(&state.recipe, &moves).await?;
        let (held, scored) = trials.score(&moves).await?;
        let number = state.rounds.len() + 1;
        let kld = mean(&held);
        info!(
            "round {number}: {bytes} B, KLD {kld:.5} over {} chunks",
            held.len()
        );
        let mut measured = measure(&moves, &held, &scored);
        let fits = |delta_bytes: i64| bytes.saturating_add_signed(delta_bytes) <= config.max_bytes;
        let taken = if bytes > config.max_bytes {
            cheapest_saving(&measured).map(|at| moves[at].clone())
        } else {
            let helping = measured
                .iter()
                .positions(|m| fits(m.delta_bytes) && m.helps());
            match helping.min_by(|a, b| measured[*a].delta.total_cmp(&measured[*b].delta)) {
                Some(at) => Some(moves[at].clone()),
                None => {
                    let joint = joint_moves(&moves, &measured, config.pairs, fits);
                    if joint.is_empty() {
                        None
                    } else {
                        let (held, scored) = trials.score(&joint).await?;
                        let together = measure(&joint, &held, &scored);
                        let best = together
                            .iter()
                            .positions(Measured::helps)
                            .min_by(|a, b| together[*a].delta.total_cmp(&together[*b].delta));
                        measured.extend(together);
                        best.map(|at| joint[at].clone())
                    }
                }
            }
        };
        state.rounds.push(Round {
            bytes,
            kld,
            moves: measured,
            taken: taken.as_ref().map(|taken| taken.name.clone()),
        });
        match &taken {
            Some(taken) => {
                info!("taking {}", taken.name);
                state.recipe = state.recipe.with(&taken.to);
            }
            None => {
                info!("no move beats the noise within {} B", config.max_bytes);
                state.settled = true;
            }
        }
        write_json(&config.state, &state)?;
        if state.settled {
            break;
        }
    }
    Ok(state)
}

fn steps(recipe: &Recipe) -> Vec<Move> {
    let groups = recipe.groups.iter().enumerate();
    groups
        .flat_map(|(at, group)| {
            group
                .ladder
                .steps(&group.ty)
                .into_iter()
                .map(move |ty| Move {
                    name: format!("{}={ty}", group.name),
                    to: vec![(at, ty.to_string())],
                })
        })
        .collect()
}

fn measure(moves: &[Move], held: &[f64], trials: &[Trial]) -> Vec<Measured> {
    let measured = moves.iter().zip(trials).map(|(step, trial)| {
        let (delta, error) = paired(held, &trial.chunks);
        info!(
            "  {:32} {:>+14} B  KLD {delta:+.5} +/- {error:.5}",
            step.name, trial.delta_bytes
        );
        Measured {
            name: step.name.clone(),
            delta_bytes: trial.delta_bytes,
            delta,
            error,
        }
    });
    measured.collect()
}

fn cheapest_saving(measured: &[Measured]) -> Option<usize> {
    let price = |at: &usize| {
        let m = &measured[*at];
        m.delta.max(0.0) / -m.delta_bytes as f64
    };
    let savings = measured.iter().positions(|m| m.delta_bytes < 0);
    // of steps that cost nothing, a sideways one saves next to nothing
    let saved = |at: &usize| measured[*at].delta_bytes;
    savings.min_by(|a, b| {
        let larger = saved(a).cmp(&saved(b));
        price(a).total_cmp(&price(b)).then(larger)
    })
}

// the up and down moves of different groups that their own prices say gain most together
fn joint_moves(
    moves: &[Move],
    measured: &[Measured],
    pairs: usize,
    fits: impl Fn(i64) -> bool,
) -> Vec<Move> {
    let ups = measured.iter().positions(|m| m.delta_bytes > 0);
    let downs = measured.iter().positions(|m| m.delta_bytes < 0);
    ups.cartesian_product(downs.collect::<Vec<_>>())
        .filter(|(up, down)| moves[*up].to[0].0 != moves[*down].to[0].0)
        .map(|(up, down)| (measured[up].delta + measured[down].delta, up, down))
        .filter(|(delta, up, down)| {
            *delta < 0.0 && fits(measured[*up].delta_bytes + measured[*down].delta_bytes)
        })
        .sorted_by(|a, b| a.0.total_cmp(&b.0))
        .take(pairs)
        .map(|(_, up, down)| Move {
            name: format!("{}+{}", moves[up].name, moves[down].name),
            to: [&moves[up].to[..], &moves[down].to[..]].concat(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::{Group, Ladder};
    use super::*;

    const TYPES: [&str; 3] = ["q4_k", "q6_k", "q8_0"];
    const CHUNKS: usize = 8;

    // a model whose groups cost what they are given, whatever the others are at, with a little noise a chunk
    struct Priced {
        // by group, then type: bytes and KL divergence
        costs: Vec<[(i64, f64); 3]>,
        noise: f64,
        at: Vec<usize>,
        builds: usize,
        scored: Vec<Vec<String>>,
    }

    impl Priced {
        fn new(costs: Vec<[(i64, f64); 3]>, noise: f64) -> Self {
            Self {
                costs,
                noise,
                at: Vec::new(),
                builds: 0,
                scored: Vec::new(),
            }
        }

        fn cost(&self, at: &[usize]) -> (i64, f64) {
            let costs = self.costs.iter().zip(at).map(|(group, at)| group[*at]);
            costs.fold((0, 0.0), |sum, cost| (sum.0 + cost.0, sum.1 + cost.1))
        }

        fn chunks(&self, at: &[usize], held: bool) -> Vec<f64> {
            let kld = self.cost(at).1;
            let noise = |chunk: usize| {
                let sign = if chunk.is_multiple_of(2) { 1.0 } else { -1.0 };
                if held { 0.0 } else { sign * self.noise }
            };
            (0..CHUNKS).map(|c| kld + c as f64 + noise(c)).collect()
        }
    }

    fn at(ty: &str) -> usize {
        TYPES.iter().position(|t| *t == ty).unwrap()
    }

    impl Trials for Priced {
        async fn build(&mut self, recipe: &Recipe, _: &[Move]) -> anyhow::Result<u64> {
            self.builds += 1;
            self.at = recipe.groups.iter().map(|group| at(&group.ty)).collect();
            Ok(self.cost(&self.at).0 as u64)
        }

        async fn score(&mut self, moves: &[Move]) -> anyhow::Result<(Vec<f64>, Vec<Trial>)> {
            self.scored
                .push(moves.iter().map(|m| m.name.clone()).collect());
            let trials = moves.iter().map(|step| {
                let mut moved = self.at.clone();
                for (group, ty) in &step.to {
                    moved[*group] = at(ty);
                }
                Trial {
                    delta_bytes: self.cost(&moved).0 - self.cost(&self.at).0,
                    chunks: self.chunks(&moved, false),
                }
            });
            let trials = trials.collect();
            Ok((self.chunks(&self.at, true), trials))
        }
    }

    fn state(types: &[&str]) -> RefineState {
        let groups = types.iter().enumerate().map(|(i, ty)| Group {
            name: format!("g{i}"),
            pattern: format!("^g{i}$"),
            ladder: Ladder::new(TYPES),
            ty: ty.to_string(),
        });
        RefineState {
            recipe: Recipe {
                groups: groups.collect(),
                rules: Vec::new(),
            },
            inputs: "tiny".into(),
            rounds: Vec::new(),
            settled: false,
        }
    }

    fn types(state: &RefineState) -> Vec<&str> {
        let groups = state.recipe.groups.iter();
        groups.map(|group| group.ty.as_str()).collect()
    }

    fn config(dir: &tempfile::TempDir, max_bytes: u64, rounds: usize) -> RefineConfig {
        RefineConfig {
            max_bytes,
            rounds,
            pairs: 3,
            state: dir.path().join("state.json"),
        }
    }

    #[tokio::test]
    async fn steps_are_taken_while_they_beat_the_noise() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        // the second group's last step gains less than its error
        let costs = vec![
            [(10, 0.9), (20, 0.5), (30, 0.1)],
            [(10, 0.5), (20, 0.2), (30, 0.199)],
        ];
        let mut priced = Priced::new(costs, 0.01);
        let done = run(&mut priced, state(&["q4_k", "q4_k"]), &config(&dir, 60, 9)).await?;
        assert_eq!(types(&done), ["q8_0", "q6_k"]);
        assert!(done.settled);
        assert_eq!(done.rounds.len(), 4);
        assert_eq!(done.rounds[0].taken.as_deref(), Some("g0=q6_k"));
        Ok(())
    }

    #[tokio::test]
    async fn a_model_over_its_size_gives_up_what_costs_least_a_byte() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let costs = vec![
            [(10, 0.9), (20, 0.5), (30, 0.1)],
            [(10, 0.3), (40, 0.2), (80, 0.1)],
        ];
        let mut priced = Priced::new(costs, 0.0);
        let done = run(&mut priced, state(&["q8_0", "q8_0"]), &config(&dir, 45, 9)).await?;
        assert_eq!(types(&done), ["q8_0", "q4_k"]);
        assert_eq!(done.rounds.last().unwrap().bytes, 40);
        Ok(())
    }

    #[test]
    fn of_steps_that_cost_nothing_the_one_that_saves_most_is_taken() {
        let step = |delta_bytes, delta| Measured {
            name: String::new(),
            delta_bytes,
            delta,
            error: 0.0,
        };
        let measured = [step(-1, -0.1), step(-50, -0.01), step(-90, 0.2)];
        assert_eq!(cheapest_saving(&measured), Some(1));
    }

    #[tokio::test]
    async fn a_pair_trades_bytes_between_two_groups() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        // full at 50: the first group's upgrade needs the bytes of the second's
        let costs = vec![
            [(10, 0.9), (20, 0.5), (30, 0.1)],
            [(10, 0.4), (30, 0.11), (40, 0.1)],
        ];
        let mut priced = Priced::new(costs, 0.0);
        let done = run(&mut priced, state(&["q4_k", "q8_0"]), &config(&dir, 50, 9)).await?;
        assert_eq!(done.rounds[0].taken.as_deref(), Some("g0=q6_k+g1=q6_k"));
        assert_eq!(types(&done), ["q8_0", "q4_k"]);
        Ok(())
    }

    #[tokio::test]
    async fn a_stopped_run_resumes_to_the_same_recipe() -> anyhow::Result<()> {
        let costs = || {
            vec![
                [(10, 0.9), (20, 0.5), (30, 0.1)],
                [(10, 0.5), (20, 0.2), (30, 0.1)],
            ]
        };
        let dir = tempfile::tempdir()?;
        let start = state(&["q4_k", "q4_k"]);
        let mut whole = Priced::new(costs(), 0.01);
        let whole = run(&mut whole, start.clone(), &config(&dir, 60, 9)).await?;
        let mut stopped = Priced::new(costs(), 0.01);
        run(&mut stopped, start, &config(&dir, 60, 2)).await?;
        let state: RefineState = super::super::read_json(&dir.path().join("state.json"))?;
        assert_eq!(state.rounds.len(), 2);
        let mut resumed = Priced::new(costs(), 0.01);
        let resumed = run(&mut resumed, state, &config(&dir, 60, 9)).await?;
        assert_eq!(resumed, whole);
        Ok(())
    }
}
