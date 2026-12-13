use crate::{Bench, GpuState, Recorder, Result, Telemetry};

/// Records one repetition of a variant's work, given its index.
pub type Rep<'a> = Box<dyn FnMut(&Recorder<'_>, usize) -> Result<()> + 'a>;
/// Reports a variant's error against a reference.
pub type Check<'a> = Box<dyn FnMut() -> Result<f64> + 'a>;

/// One way of doing the work a comparison times.
pub struct Variant<'a> {
    pub name: String,
    /// Records one repetition, given its index (to rotate inputs past the caches).
    pub rep: Rep<'a>,
    /// The error of what the timed repetitions left against a reference, compared with [`Compare::tolerance`].
    pub check: Option<Check<'a>>,
    /// A deliberately broken variant (an offset off by one, a skipped step) the check must catch: a break probe. It is
    /// checked, not timed.
    pub mutant: bool,
}

impl<'a> Variant<'a> {
    pub fn new(
        name: impl Into<String>,
        rep: impl FnMut(&Recorder<'_>, usize) -> Result<()> + 'a,
    ) -> Self {
        Self {
            name: name.into(),
            rep: Box::new(rep),
            check: None,
            mutant: false,
        }
    }

    /// With `check` run after its first timed run.
    pub fn checked(mut self, check: impl FnMut() -> Result<f64> + 'a) -> Self {
        self.check = Some(Box::new(check));
        self
    }

    /// As a break probe: its check must fail.
    pub fn mutant(mut self) -> Self {
        self.mutant = true;
        self
    }
}

/// How a comparison runs: `rounds` of every variant in turn (alternating the order each round, so drift in clocks
/// or temperature falls on all alike), each timing `reps` repetitions after `warmup`.
#[derive(Clone, Copy, Debug)]
pub struct Compare {
    pub rounds: usize,
    pub warmup: usize,
    pub reps: usize,
    /// The largest error a variant's check may report.
    pub tolerance: f64,
    /// Each repetition waits for the one before (a barrier after it), as a decode step's layers do; otherwise
    /// independent repetitions may overlap, which real dependent work cannot.
    pub serial: bool,
}

impl Default for Compare {
    fn default() -> Self {
        Self {
            rounds: 5,
            warmup: 20,
            reps: 100,
            tolerance: 0.0,
            serial: false,
        }
    }
}

/// One variant's results.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub name: String,
    pub mutant: bool,
    /// GPU nanoseconds a repetition, one per round.
    pub samples: Vec<f64>,
    /// Barriers and commands a repetition records.
    pub barriers: f64,
    /// Of `barriers`, those within a repetition; the rest are between repetitions.
    pub barriers_within: f64,
    pub commands: f64,
    pub error: Option<f64>,
    /// The pipelines it dispatched, with the driver's statistics (under [`crate::STATISTICS_ENV`]).
    pub pipelines: Vec<crate::PipelineStatistics>,
    /// The pipelines it dispatched, with their units.
    pub units: Vec<(&'static str, crate::Unit)>,
    /// Its hardware counters, or why there are none; asked for by [`crate::COUNTERS_ENV`].
    pub counters: Option<std::result::Result<crate::Counters, String>>,
}

impl Outcome {
    pub fn median(&self) -> f64 {
        let mut sorted = self.samples.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN)
    }

    /// Barriers a repetition waits on for the one before.
    pub fn between(&self) -> f64 {
        self.barriers - self.barriers_within
    }

    /// Whether its samples' range meets `other`'s: their difference is within the rounds' noise.
    pub fn overlaps(&self, other: &Outcome) -> bool {
        let range = |o: &Outcome| {
            o.samples
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &s| {
                    (lo.min(s), hi.max(s))
                })
        };
        let ((lo, hi), (other_lo, other_hi)) = (range(self), range(other));
        lo <= other_hi && other_lo <= hi
    }

    /// The samples' range as a fraction of the median.
    pub fn spread(&self) -> f64 {
        let (min, max) = self
            .samples
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &s| {
                (lo.min(s), hi.max(s))
            });
        (max - min) / self.median()
    }
}

/// What [`Bench::compare`] found: each variant's outcome, the GPU's state before each sample, and the problems that
/// make the comparison untrustworthy.
#[derive(Clone, Debug)]
pub struct Comparison {
    pub outcomes: Vec<Outcome>,
    /// The GPU's state right after each timed sample, in run order, with the variant's index.
    pub states: Vec<(usize, Option<GpuState>)>,
    /// A failed check, a check a mutant passes, variants ordered by different barriers, a slowed clock.
    pub problems: Vec<String>,
}

impl std::fmt::Display for Comparison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let first = self.outcomes.iter().find(|o| !o.mutant);
        let base = first.map(Outcome::median);
        for o in &self.outcomes {
            let error = o
                .error
                .map_or_else(String::new, |e| format!(", error {e:.3e}"));
            if o.mutant {
                writeln!(f, "  {:<28} (break probe{error})", o.name)?;
                continue;
            }
            let ratio = base.map_or(1.0, |b| o.median() / b);
            // a ratio whose samples meet the first variant's is noise, not a difference
            let noise = first.is_some_and(|b| !std::ptr::eq(b, o) && o.overlaps(b));
            let mark = if noise { "~" } else { " " };
            writeln!(
                f,
                "  {:<28} {:>9.2} us {mark}x{ratio:.3}  spread {:>4.1}%  barriers {:.1} within + {:.1} between, {:.1} \
                 commands a rep{error}",
                o.name,
                o.median() / 1e3,
                100.0 * o.spread(),
                o.barriers_within,
                o.between(),
                o.commands,
            )?;
            for (name, executables) in &o.pipelines {
                for executable in executables.iter() {
                    writeln!(f, "    {name}: {}", executable.summary())?;
                }
            }
            match &o.counters {
                Some(Ok(counters)) => writeln!(f, "  {counters}")?,
                Some(Err(why)) => writeln!(f, "    counters: none ({why})")?,
                None => {}
            }
        }
        let sampled: Vec<&GpuState> = self.states.iter().filter_map(|(_, s)| s.as_ref()).collect();
        if let (Some(lo), Some(hi)) = (
            sampled.iter().map(|s| s.sm_mhz).min(),
            sampled.iter().map(|s| s.sm_mhz).max(),
        ) {
            let temps = sampled.iter().map(|s| s.temp_c);
            let (cool, hot) = temps.fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), t| {
                (a.min(t), b.max(t))
            });
            writeln!(f, "  clocks {lo}-{hi} MHz, {cool:.0}-{hot:.0} C")?;
        }
        for problem in &self.problems {
            writeln!(f, "  PROBLEM: {problem}")?;
        }
        Ok(())
    }
}

impl Bench {
    /// Times `variants` against each other as [`Compare`] says, checks each that has a check, and reports what would
    /// make the comparison wrong: a variant that fails its check, a mutant its check misses, variants whose
    /// barriers differ (a variant that drops a buffer can drop a barrier with it, and look faster for that alone), or a
    /// GPU slowed by power or heat while sampling.
    pub fn compare(&self, variants: &mut [Variant<'_>], opts: &Compare) -> Result<Comparison> {
        let telemetry = Telemetry::new(self.device());
        self.warm_up(&telemetry)?;
        let mut outcomes: Vec<Outcome> = variants
            .iter()
            .map(|v| Outcome {
                name: v.name.clone(),
                mutant: v.mutant,
                samples: Vec::with_capacity(opts.rounds),
                barriers: 0.0,
                barriers_within: 0.0,
                commands: 0.0,
                error: None,
                pipelines: Vec::new(),
                units: Vec::new(),
                counters: None,
            })
            .collect();
        let mut states = Vec::new();
        let mut problems = Vec::new();
        for (i, variant) in variants.iter_mut().enumerate().filter(|(_, v)| v.mutant) {
            self.sample(1, 1, &mut serialized(&mut variant.rep, opts.serial))?;
            outcomes[i].error = variant.check.as_mut().map(|check| check()).transpose()?;
        }
        for round in 0..opts.rounds {
            let mut order: Vec<usize> = (0..variants.len())
                .filter(|&i| !variants[i].mutant)
                .collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for i in order {
                let mut sample = self.sample(
                    opts.warmup,
                    opts.reps,
                    &mut serialized(&mut variants[i].rep, opts.serial),
                )?;
                // right after the work, while its clocks still hold; a sample taken idle is taken again once warm
                let mut state = telemetry.sample();
                if state.as_ref().and_then(GpuState::problem).is_some()
                    && self.warm_up(&telemetry)?
                {
                    sample = self.sample(
                        opts.warmup,
                        opts.reps,
                        &mut serialized(&mut variants[i].rep, opts.serial),
                    )?;
                    state = telemetry.sample();
                }
                if let Some(problem) = state.as_ref().and_then(GpuState::problem) {
                    problems.push(format!("round {round}, {}: {problem}", variants[i].name));
                }
                states.push((i, state));
                let outcome = &mut outcomes[i];
                outcome.samples.push(sample.ns);
                (outcome.barriers, outcome.barriers_within, outcome.commands) =
                    (sample.barriers, sample.barriers_within, sample.commands);
                outcome.pipelines = sample.pipelines;
                outcome.units = sample.units;
                if round == 0 {
                    outcome.error = variants[i]
                        .check
                        .as_mut()
                        .map(|check| check())
                        .transpose()?;
                }
            }
        }
        // after the timed rounds, so sampling never sits between them
        if crate::counters::wanted() {
            for (variant, outcome) in variants
                .iter_mut()
                .zip(outcomes.iter_mut())
                .filter(|(v, _)| !v.mutant)
            {
                outcome.counters = Some(self.counters(
                    opts.warmup,
                    opts.reps,
                    &mut serialized(&mut variant.rep, opts.serial),
                )?);
            }
        }
        for o in &outcomes {
            match (o.error, o.mutant) {
                (Some(e), false) if e.is_nan() || e > opts.tolerance => problems.push(format!(
                    "{} fails its check: error {e:.3e} past {:.3e}",
                    o.name, opts.tolerance
                )),
                (Some(e), true) if e <= opts.tolerance => problems.push(format!(
                    "the check misses break probe {}: error {e:.3e} within {:.3e}",
                    o.name, opts.tolerance
                )),
                (None, true) => problems.push(format!("break probe {} has no check", o.name)),
                _ => {}
            }
        }
        let timed: Vec<&Outcome> = outcomes.iter().filter(|o| !o.mutant).collect();
        if let Some(first) = timed.first() {
            for o in &timed[1..] {
                if o.overlaps(first) {
                    problems.push(format!(
                        "{} and {} are within noise: their samples' ranges meet (ratio marked ~); more rounds, or a \
                         steadier clock",
                        o.name, first.name
                    ));
                }
                // within a repetition, more barriers are more steps (a quantize before a matvec), part of what is
                // timed; between repetitions, fewer let one overlap the next where the other waits
                let (between, first_between) = (o.between(), first.between());
                if (between - first_between).abs() > BARRIER_SLACK {
                    problems.push(format!(
                        "{} waits on {between:.1} barriers between repetitions, {} on {first_between:.1}: one may \
                         overlap its next repetition where the other waits (Compare::serial makes all wait)",
                        o.name, first.name
                    ));
                }
            }
        }
        Ok(Comparison {
            outcomes,
            states,
            problems,
        })
    }
}

// `rep`, with a full barrier after each repetition where `serial`
fn serialized<'r, 'a>(
    rep: &'r mut Rep<'a>,
    serial: bool,
) -> impl FnMut(&Recorder<'_>, usize) -> Result<()> + 'r {
    move |r, i| {
        rep(r, i)?;
        if serial {
            r.full_barrier();
        }
        Ok(())
    }
}

// barriers a repetition may differ by without a warning: the one after a timer mark spreads over the repetitions
const BARRIER_SLACK: f64 = 0.05;

#[cfg(test)]
mod tests {
    use super::{Comparison, Outcome};

    fn outcome(name: &str, samples: &[f64]) -> Outcome {
        Outcome {
            name: name.into(),
            mutant: false,
            samples: samples.to_vec(),
            barriers: 0.0,
            barriers_within: 0.0,
            commands: 0.0,
            error: None,
            pipelines: Vec::new(),
            units: Vec::new(),
            counters: None,
        }
    }

    // a variant whose samples meet the first's is marked as noise; one clear of them keeps a plain ratio
    #[test]
    fn a_ratio_within_the_rounds_noise_is_marked() {
        let base = outcome("base", &[100.0, 110.0, 120.0]);
        let near = outcome("near", &[115.0, 125.0, 130.0]);
        let far = outcome("far", &[60.0, 62.0, 64.0]);
        assert!(near.overlaps(&base) && base.overlaps(&near));
        assert!(!far.overlaps(&base));
        let text = Comparison {
            outcomes: vec![base, near, far],
            states: Vec::new(),
            problems: Vec::new(),
        }
        .to_string();
        let line = |name: &str| {
            text.lines()
                .find(|l| l.trim_start().starts_with(name))
                .unwrap_or_default()
        };
        assert!(line("near").contains("~x1.136"), "{text}");
        assert!(line("far").contains(" x0.564"), "{text}");
        assert!(line("base").contains(" x1.000"), "{text}");
    }
}
