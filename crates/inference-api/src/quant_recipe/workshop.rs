use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::Context;
use inference_core::TokenSource;
use inference_tensor::quantized::gguf_file::Header;
use regex::Regex;
use tracing::{debug, info};

use super::refine::{Move, Trial, Trials};
use super::{PART, Price, Recipe, SweepTable, mean, paired};
use crate::engine::{KldScoreConfig, MeasureConfig, ModelDType};
use crate::engine_logits::KldRun;
use crate::gguf_requantize::{RequantizeInputs, Requantizer, takes_hessians, writable_type};
use crate::measure::{Placement, ScoringPath, measure, measured_model, measuring_spec};

const BASE: &str = "recipe.gguf";
const NEXT_BASE: &str = "recipe-next.gguf";
const OVERLAY_PREFIX: &str = "overlay-";
const SCORES: &str = "scores.json";
// what the files in a work directory were built from
const INPUTS: &str = "inputs.txt";
// kept free beside the files a round writes, whose sizes move a little with its steps
const DISK_MARGIN: u64 = 8 << 30;
// the fewest a standard error can be taken over
const MIN_CHUNKS: usize = 2;
// an expert's scale beside its weights in the types that take one, counted with them
const SCALE_SUFFIX: &str = ".scale";
// a hybrid mixture of experts' names in one alternation pass the default limit
const PATTERN_BYTES: usize = 1 << 28;

/// What recipes are scored against, and where their files go meanwhile.
#[derive(Debug, Clone)]
pub struct Scoring {
    /// llama-perplexity KL divergence bases; each move is scored on every one.
    pub bases: Vec<PathBuf>,
    /// The original model whose configuration a multimodal GGUF needs.
    pub tok_model_id: Option<String>,
    pub device: Option<String>,
    pub token_source: TokenSource,
    /// Holds the quantized model and an overlay for each move of a round.
    pub work: PathBuf,
}

impl Scoring {
    pub(super) fn identity(&self, inputs: &RequantizeInputs) -> anyhow::Result<String> {
        let bases = self.bases.iter().map(|base| base.display().to_string());
        let bases = bases.collect::<Vec<_>>().join(", ");
        Ok(format!("{}, scored on {bases}", inputs.identity()?))
    }

    // the model at `model` and each candidate, a score a base each
    async fn score(&self, model: &Path, candidates: Vec<PathBuf>) -> anyhow::Result<Vec<KldRun>> {
        let model = measured_model(
            model.display().to_string(),
            self.tok_model_id.clone(),
            ModelDType::BF16,
            &self.token_source,
        )
        .await?;
        let spec = measuring_spec(model, self.device.clone(), &self.token_source);
        let scores = self.work.join(SCORES);
        let config = MeasureConfig::Score(KldScoreConfig {
            bases: self.bases.clone(),
            candidates,
            scores_out: Some(scores.clone()),
        });
        measure(spec, config, Placement::Streamed, ScoringPath::Prompt).await?;
        let runs: Vec<KldRun> = super::read_json(&scores)?;
        std::fs::remove_file(scores)?;
        if runs.iter().any(|run| chunks(run).len() < MIN_CHUNKS) {
            anyhow::bail!("the bases need {MIN_CHUNKS} chunks or more to tell a change from noise");
        }
        Ok(runs)
    }
}

fn chunks(run: &KldRun) -> Vec<f64> {
    let scores = run.scores.iter();
    scores.flat_map(|score| score.chunk_klds.clone()).collect()
}

struct Overlay {
    path: PathBuf,
    // by tensor
    bytes: HashMap<String, u64>,
}

// a recipe's quantized model, and moves from it as overlays of the tensors they change
pub(super) struct Workshop<'a> {
    scoring: &'a Scoring,
    requantizer: Requantizer,
    names: Vec<String>,
    recipe: Recipe,
    held: HashMap<String, u64>,
    // a group's overlay depends on its own type alone, so it serves every round that prices that step
    overlays: BTreeMap<String, Overlay>,
    // a finished model in the work directory is of these inputs
    built: bool,
}

impl<'a> Workshop<'a> {
    /// `resumed`: files an earlier run over the same inputs and groups left are used again.
    pub fn new(
        inputs: &RequantizeInputs,
        scoring: &'a Scoring,
        recipe: &Recipe,
        resumed: bool,
    ) -> anyhow::Result<Self> {
        std::fs::create_dir_all(&scoring.work)?;
        let requantizer = Requantizer::open(inputs)?;
        let mut workshop = Self {
            names: requantizer.header().tensor_order.clone(),
            scoring,
            requantizer,
            recipe: recipe.clone(),
            held: HashMap::new(),
            overlays: BTreeMap::new(),
            built: false,
        };
        workshop.check_hessians()?;
        let patterns = recipe.groups.iter().map(|group| &group.pattern);
        let patterns = patterns.chain(&recipe.rules).cloned().collect::<Vec<_>>();
        let made_of = format!("{}\n{}\n", scoring.identity(inputs)?, patterns.join("\n"));
        let inputs_file = scoring.work.join(INPUTS);
        let ours = std::fs::read_to_string(&inputs_file).is_ok_and(|earlier| earlier == made_of);
        if resumed && ours {
            workshop.adopt()?;
        } else {
            workshop.clear()?;
            std::fs::write(inputs_file, made_of)?;
        }
        Ok(workshop)
    }

    // every type a group may take is one its tensors' Hessians can be used with
    fn check_hessians(&self) -> anyhow::Result<()> {
        let Some(hessians) = &self.requantizer.plan.hessians else {
            return Ok(());
        };
        for (at, group) in self.recipe.groups.iter().enumerate() {
            let tensors = self.tensors_of(&self.recipe, &[at])?;
            if !tensors.iter().any(|name| hessians.covers(name)) {
                continue;
            }
            for ty in group.ladder.types() {
                if !takes_hessians(writable_type(ty)?) {
                    anyhow::bail!(
                        "group `{}` cannot step to `{ty}`: it has no GPTQ error feedback for the group's Hessians",
                        group.name
                    );
                }
            }
        }
        Ok(())
    }

    fn file(&self, name: &str) -> PathBuf {
        self.scoring.work.join(name)
    }

    fn overlay_file(&self, step: &str) -> PathBuf {
        self.file(&format!("{OVERLAY_PREFIX}{step}.gguf"))
    }

    fn adopt(&mut self) -> anyhow::Result<()> {
        self.built = self.file(BASE).exists();
        for group in &self.recipe.groups {
            for ty in group.ladder.types() {
                let step = format!("{}={ty}", group.name);
                let path = self.overlay_file(&step);
                if path.exists() {
                    let bytes = stored_bytes(&path)?;
                    self.overlays.insert(step, Overlay { path, bytes });
                }
            }
        }
        Ok(())
    }

    /// Removes the files this module writes from the work directory.
    pub fn clear(&mut self) -> anyhow::Result<()> {
        if self.file(BASE).exists() && !self.file(INPUTS).exists() {
            anyhow::bail!(
                "`{}` was not written by a recipe run; give another work directory",
                self.file(BASE).display()
            );
        }
        self.overlays.clear();
        self.built = false;
        for entry in std::fs::read_dir(&self.scoring.work)? {
            let path = entry?.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if name == BASE
                || name == NEXT_BASE
                || name == INPUTS
                || name.starts_with(OVERLAY_PREFIX)
            {
                std::fs::remove_file(&path)?;
            }
        }
        Ok(())
    }

    fn remove_overlay(&mut self, step: &str) -> anyhow::Result<()> {
        if let Some(overlay) = self.overlays.remove(step) {
            std::fs::remove_file(overlay.path)?;
        }
        Ok(())
    }

    pub fn keep_overlays(&mut self, moves: &[Move]) -> anyhow::Result<()> {
        let wanted: BTreeSet<&str> = moves.iter().map(|m| m.name.as_str()).collect();
        let unwanted = self
            .overlays
            .keys()
            .filter(|step| !wanted.contains(step.as_str()));
        for step in unwanted.cloned().collect::<Vec<_>>() {
            self.remove_overlay(&step)?;
        }
        Ok(())
    }

    fn room(&self) -> u64 {
        // a filesystem that does not say is taken to have it
        inference_selection::available_bytes(&self.scoring.work).unwrap_or(u64::MAX)
    }

    // the tensors `groups` set the type of: an earlier group's or rule's are not theirs
    fn tensors_of(&self, recipe: &Recipe, groups: &[usize]) -> anyhow::Result<Vec<&str>> {
        let rules = recipe.typed_rules()?;
        let of = self.names.iter().filter(|name| {
            let rule = rules.iter().position(|(pattern, _)| pattern.is_match(name));
            rule.is_some_and(|rule| groups.contains(&rule))
        });
        Ok(of.map(String::as_str).collect())
    }

    fn write(
        &mut self,
        recipe: &Recipe,
        only: Option<Regex>,
        reuse: Vec<PathBuf>,
        out: &Path,
    ) -> anyhow::Result<HashMap<String, u64>> {
        self.requantizer.plan.rules = recipe.typed_rules()?;
        self.requantizer.plan.only = only;
        self.requantizer.plan.reuse = reuse;
        let part = out.with_added_extension(PART);
        self.requantizer
            .write(&part, |i, n, name| debug!("[{}/{n}] {name}", i + 1))?;
        std::fs::rename(&part, out)?;
        stored_bytes(out)
    }

    fn overlay(&mut self, step: &Move) -> anyhow::Result<&Overlay> {
        if !self.overlays.contains_key(&step.name) {
            let moved = self.recipe.with(&step.to);
            let groups: Vec<usize> = step.to.iter().map(|(group, _)| *group).collect();
            let tensors = self.tensors_of(&moved, &groups)?;
            if tensors.is_empty() {
                anyhow::bail!("`{}` names no tensor of the model", step.name);
            }
            let only = exactly(&tensors)?;
            let reuse = self.overlays.values().map(|overlay| overlay.path.clone());
            let reuse = if step.to.len() > 1 {
                reuse.collect()
            } else {
                Vec::new()
            };
            let path = self.overlay_file(&step.name);
            let bytes = self.write(&moved, Some(only), reuse, &path)?;
            self.overlays
                .insert(step.name.clone(), Overlay { path, bytes });
        }
        Ok(&self.overlays[&step.name])
    }

    // the disk an overlay takes, before it is written
    fn overlay_room(&self, step: &Move) -> anyhow::Result<u64> {
        let header = self.requantizer.header();
        let mut room = 0;
        for (group, ty) in &step.to {
            let ty = writable_type(ty)?;
            for name in self.tensors_of(&self.recipe, &[*group])? {
                let dims = header.tensor_infos[name].shape.dims();
                let (cols, rows) = dims.split_last().context("a scalar has no type to take")?;
                let row = ty.row_bytes(*cols);
                let row = row.with_context(|| format!("{ty:?} rows cannot hold {cols} values"))?;
                room += (rows.iter().product::<usize>() * row) as u64;
            }
        }
        Ok(room)
    }

    // how much larger the model is with the overlay's tensors
    fn delta_bytes(&self, overlay: &Overlay) -> i64 {
        let deltas = overlay.bytes.iter().map(|(name, bytes)| {
            let held = self.held.get(name).copied().unwrap_or_default();
            *bytes as i64 - held as i64
        });
        deltas.sum()
    }
}

impl Trials for Workshop<'_> {
    async fn build(&mut self, recipe: &Recipe, moves: &[Move]) -> anyhow::Result<u64> {
        let (base, next) = (self.file(BASE), self.file(NEXT_BASE));
        self.recipe = recipe.clone();
        let size = |path: &Path| std::fs::metadata(path).map_or(0, |held| held.len());
        // the next model needs about the last one's room beside it: what no move reads again goes first, then the
        // largest overlays, which are built again if read
        let need = size(&base) + DISK_MARGIN;
        if self.room() < need {
            self.keep_overlays(moves)?;
        }
        while self.room() < need {
            let largest = self.overlays.iter().max_by_key(|(_, o)| size(&o.path));
            let Some(step) = largest.map(|(step, _)| step.clone()) else {
                break;
            };
            self.remove_overlay(&step)?;
        }
        let overlays = self.overlays.values().map(|overlay| overlay.path.clone());
        let reuse = self.built.then(|| base.clone());
        let reuse = reuse.into_iter().chain(overlays).collect();
        self.held = self.write(recipe, None, reuse, &next)?;
        std::fs::rename(&next, &base)?;
        self.built = true;
        self.keep_overlays(moves)?;
        Ok(size(&base))
    }

    async fn score(&mut self, moves: &[Move]) -> anyhow::Result<(Vec<f64>, Vec<Trial>)> {
        let mut candidates = Vec::with_capacity(moves.len());
        for step in moves {
            candidates.push(self.overlay(step)?.path.clone());
        }
        let runs = self.scoring.score(&self.file(BASE), candidates).await?;
        let trials = moves.iter().zip(&runs[1..]).map(|(step, run)| Trial {
            delta_bytes: self.delta_bytes(&self.overlays[&step.name]),
            chunks: chunks(run),
        });
        Ok((chunks(&runs[0]), trials.collect()))
    }
}

/// Prices every type of every group's ladder over `recipe`, one group moved at a time.
pub async fn sweep(
    inputs: &RequantizeInputs,
    scoring: &Scoring,
    recipe: &Recipe,
) -> anyhow::Result<SweepTable> {
    recipe.check()?;
    let mut workshop = Workshop::new(inputs, scoring, recipe, false)?;
    let bytes = workshop.build(recipe, &[]).await?;
    let groups = recipe.groups.iter().enumerate();
    let moves: Vec<Move> = groups
        .flat_map(|(at, group)| {
            let types = group.ladder.types().filter(|ty| *ty != group.ty);
            types.map(move |ty| Move {
                name: format!("{}={ty}", group.name),
                to: vec![(at, ty.to_string())],
            })
        })
        .collect();
    let mut table = SweepTable {
        recipe: recipe.clone(),
        bytes,
        kld: 0.0,
        prices: BTreeMap::new(),
    };
    let mut rest = &moves[..];
    loop {
        // as many overlays at once as the disk takes, scored in one pass over the model
        let mut fitting = 0;
        while let Some(step) = rest.get(fitting) {
            if fitting > 0 && workshop.room() < DISK_MARGIN + workshop.overlay_room(step)? {
                break;
            }
            workshop.overlay(step)?;
            fitting += 1;
        }
        let (scored, after) = rest.split_at(fitting);
        let (held, trials) = workshop.score(scored).await?;
        table.kld = mean(&held);
        for (step, trial) in scored.iter().zip(trials) {
            let (delta, error) = paired(&held, &trial.chunks);
            let price = Price {
                bytes: bytes.saturating_add_signed(trial.delta_bytes),
                kld: table.kld + delta,
                error,
            };
            info!(
                "{:32} {:>14} B  KLD {:.5} +/- {error:.5}",
                step.name, price.bytes, price.kld
            );
            let (group, ty) = &step.to[0];
            let prices = table.prices.entry(recipe.groups[*group].name.clone());
            prices.or_default().insert(ty.clone(), price);
        }
        workshop.keep_overlays(&[])?;
        rest = after;
        if rest.is_empty() {
            break;
        }
    }
    workshop.clear()?;
    Ok(table)
}

/// A recipe's size and scores, with its change from the first recipe's KL divergence and the error of that.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MeasuredRecipe {
    pub name: String,
    pub bytes: u64,
    pub delta: f64,
    pub error: f64,
    pub run: KldRun,
}

/// Quantizes the model by the first recipe, and by the others the tensors they set otherwise, and scores each.
pub async fn measure_recipes(
    inputs: &RequantizeInputs,
    scoring: &Scoring,
    recipes: &[(String, Recipe)],
) -> anyhow::Result<Vec<MeasuredRecipe>> {
    let Some(((_, first), others)) = recipes.split_first() else {
        return Ok(Vec::new());
    };
    let mut workshop = Workshop::new(inputs, scoring, first, false)?;
    let bytes = workshop.build(first, &[]).await?;
    let types = |recipe: &Recipe| -> anyhow::Result<Vec<_>> {
        let rules = recipe.typed_rules()?;
        let of = |name: &String| {
            rules
                .iter()
                .find(|(p, _)| p.is_match(name))
                .map(|(_, t)| *t)
        };
        Ok(workshop.names.iter().map(of).collect())
    };
    let held_types = types(first)?;
    let changed = others
        .iter()
        .map(|(_, recipe)| -> anyhow::Result<Vec<String>> {
            let changes = workshop
                .names
                .iter()
                .zip(held_types.iter().zip(types(recipe)?));
            let changes = changes.filter(|(_, (held, other))| **held != *other);
            Ok(changes.map(|(name, _)| name.clone()).collect())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut sizes = vec![bytes];
    let mut candidates = Vec::new();
    // which of the scored runs is each recipe's: one that changes nothing is the first
    let mut run_of = vec![0];
    for (at, ((_, recipe), tensors)) in others.iter().zip(&changed).enumerate() {
        if tensors.is_empty() {
            sizes.push(bytes);
            run_of.push(0);
            continue;
        }
        let tensors: Vec<&str> = tensors.iter().map(String::as_str).collect();
        let path = workshop.overlay_file(&at.to_string());
        let reuse = candidates.clone();
        let stored = workshop.write(recipe, Some(exactly(&tensors)?), reuse, &path)?;
        let overlay = Overlay {
            path: path.clone(),
            bytes: stored,
        };
        sizes.push(bytes.saturating_add_signed(workshop.delta_bytes(&overlay)));
        candidates.push(path);
        run_of.push(candidates.len());
    }
    let runs = scoring.score(&workshop.file(BASE), candidates).await?;
    workshop.clear()?;
    let held = chunks(&runs[0]);
    let measured = recipes.iter().zip(sizes).zip(run_of);
    Ok(measured
        .map(|(((name, _), bytes), run)| {
            let (delta, error) = paired(&held, &chunks(&runs[run]));
            MeasuredRecipe {
                name: name.clone(),
                bytes,
                delta,
                error,
                run: KldRun {
                    name: name.clone(),
                    scores: runs[run].scores.clone(),
                },
            }
        })
        .collect())
}

fn exactly(names: &[&str]) -> anyhow::Result<Regex> {
    let names: Vec<_> = names.iter().map(|name| regex::escape(name)).collect();
    let pattern = format!("^(?:{})$", names.join("|"));
    Ok(regex::RegexBuilder::new(&pattern)
        .size_limit(PATTERN_BYTES)
        .build()?)
}

// each tensor's bytes in a GGUF with its padding, its scales counted with it
fn stored_bytes(path: &Path) -> anyhow::Result<HashMap<String, u64>> {
    let mut file = std::io::BufReader::new(std::fs::File::open(path)?);
    let header = Header::read_summary(&mut file)?;
    let data = file.get_ref().metadata()?.len() - header.tensor_data_offset;
    let mut starts: Vec<(u64, &str)> = header
        .tensor_infos
        .iter()
        .map(|(name, info)| (info.offset, name.as_str()))
        .collect();
    starts.sort_unstable();
    let ends = starts.iter().skip(1).map(|(start, _)| *start);
    let mut bytes = HashMap::new();
    for ((start, name), end) in starts.iter().zip(ends.chain([data])) {
        let tensor = name.strip_suffix(SCALE_SUFFIX).unwrap_or(name);
        *bytes.entry(tensor.to_string()).or_default() += end - start;
    }
    Ok(bytes)
}
