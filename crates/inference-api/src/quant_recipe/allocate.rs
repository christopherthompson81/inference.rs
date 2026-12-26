use super::{Recipe, SweepTable};

/// What an allocation must keep to; it makes the other as small as it can.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    MaxBytes(u64),
    MaxKld(f64),
}

// a choice of types for the first groups: what it adds to the model, and the choice before it with its last type
#[derive(Clone, Copy)]
struct Choice {
    bytes: i64,
    kld: f64,
    before: usize,
    option: usize,
}

/// The swept recipe with the types that meet `target` best, and the size and KL divergence they are predicted: the
/// groups' costs summed, near what they cost together while each is small. `None` when nothing meets it.
pub fn allocate(table: &SweepTable, target: Target) -> Option<(Recipe, u64, f64)> {
    let groups = &table.recipe.groups;
    let options: Vec<Vec<(&str, i64, f64)>> = groups
        .iter()
        .map(|group| {
            let priced = table.prices.get(&group.name).into_iter().flatten();
            let priced = priced
                .filter(|(ty, _)| **ty != group.ty)
                .map(|(ty, price)| {
                    let bytes = price.bytes as i64 - table.bytes as i64;
                    (ty.as_str(), bytes, price.kld - table.kld)
                });
            std::iter::once((group.ty.as_str(), 0, 0.0))
                .chain(priced)
                .collect()
        })
        .collect();
    let mut stages = vec![vec![Choice {
        bytes: 0,
        kld: 0.0,
        before: 0,
        option: 0,
    }]];
    for options in &options {
        let mut next = Vec::new();
        for (before, choice) in stages[stages.len() - 1].iter().enumerate() {
            for (option, (_, bytes, kld)) in options.iter().enumerate() {
                next.push(Choice {
                    bytes: choice.bytes + bytes,
                    kld: choice.kld + kld,
                    before,
                    option,
                });
            }
        }
        // only a choice no other beats in both can start the best one: each size with the least cost of any up to it
        next.sort_by(|a, b| a.bytes.cmp(&b.bytes).then(a.kld.total_cmp(&b.kld)));
        let mut least = f64::INFINITY;
        next.retain(|choice| {
            let better = choice.kld < least;
            least = least.min(choice.kld);
            better
        });
        stages.push(next);
    }
    let size = |choice: &Choice| table.bytes.saturating_add_signed(choice.bytes);
    let kld = |choice: &Choice| table.kld + choice.kld;
    // sizes rise and costs fall along the last stage
    let ends = &stages[stages.len() - 1];
    let mut at = match target {
        Target::MaxBytes(max) => ends.iter().rposition(|choice| size(choice) <= max),
        Target::MaxKld(max) => ends.iter().position(|choice| kld(choice) <= max),
    }?;
    let predicted = (size(&ends[at]), kld(&ends[at]));
    let mut recipe = table.recipe.clone();
    for (group, stage) in stages[1..].iter().enumerate().rev() {
        let choice = stage[at];
        recipe.groups[group].ty = options[group][choice.option].0.to_string();
        at = choice.before;
    }
    Some((recipe, predicted.0, predicted.1))
}

#[cfg(test)]
mod tests {
    use itertools::Itertools;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    use super::super::{Group, Ladder, Price};
    use super::*;

    const TYPES: [&str; 4] = ["q4_k", "q5_k", "q6_k", "q8_0"];
    const BYTES: u64 = 10_000;
    const KLD: f64 = 0.5;

    // prices a real sweep has too: some upgrades measure worse, some downgrades better
    fn table(rng: &mut StdRng, groups: usize) -> SweepTable {
        let groups = (0..groups).map(|i| Group {
            name: format!("g{i}"),
            pattern: format!("^g{i}$"),
            ladder: Ladder::new(TYPES),
            ty: TYPES[rng.random_range(0..TYPES.len())].into(),
        });
        let recipe = Recipe {
            groups: groups.collect(),
            rules: Vec::new(),
        };
        let prices = recipe.groups.iter().map(|group| {
            let own = TYPES.iter().position(|ty| *ty == group.ty).unwrap() as i64;
            let others = (0..TYPES.len() as i64).filter(|ty| *ty != own);
            let prices = others.map(|ty| {
                let bytes = BYTES as i64 + (ty - own) * rng.random_range(1..400);
                let price = Price {
                    bytes: bytes as u64,
                    kld: KLD + (own - ty) as f64 * rng.random_range(-0.002..0.01),
                    error: 0.0,
                };
                (TYPES[ty as usize].to_string(), price)
            });
            (group.name.clone(), prices.collect())
        });
        SweepTable {
            prices: prices.collect(),
            recipe,
            bytes: BYTES,
            kld: KLD,
        }
    }

    fn predicted(table: &SweepTable, types: &[&str]) -> (u64, f64) {
        let mut sum = (table.bytes as i64, table.kld);
        for (group, ty) in table.recipe.groups.iter().zip(types) {
            if group.ty != *ty {
                let price = &table.prices[&group.name][*ty];
                sum.0 += price.bytes as i64 - table.bytes as i64;
                sum.1 += price.kld - table.kld;
            }
        }
        (sum.0 as u64, sum.1)
    }

    #[test]
    fn an_allocation_is_the_best_of_every_combination() {
        let rng = &mut StdRng::seed_from_u64(7);
        let (mut met, mut missed) = (0, 0);
        for case in 0..200 {
            let groups = rng.random_range(1..=5);
            let table = table(rng, groups);
            let all: Vec<(u64, f64)> = (0..groups)
                .map(|_| TYPES)
                .multi_cartesian_product()
                .map(|types| predicted(&table, &types))
                .collect();
            let max_bytes = BYTES - 1000 + rng.random_range(0..2000);
            let max_kld = KLD + rng.random_range(-0.02..0.05);
            let least_kld = all.iter().filter(|(bytes, _)| *bytes <= max_bytes);
            let least_kld = least_kld.map(|(_, kld)| *kld).min_by(f64::total_cmp);
            let least_bytes = all.iter().filter(|(_, kld)| *kld <= max_kld);
            let least_bytes = least_bytes.map(|(bytes, _)| *bytes).min();
            let by_bytes = allocate(&table, Target::MaxBytes(max_bytes));
            let by_kld = allocate(&table, Target::MaxKld(max_kld));
            assert_eq!(by_bytes.is_some(), least_kld.is_some(), "{case}");
            assert_eq!(by_kld.is_some(), least_bytes.is_some(), "{case}");
            for (found, bytes) in [(by_bytes, true), (by_kld, false)] {
                let Some((recipe, size, kld)) = found else {
                    missed += 1;
                    continue;
                };
                met += 1;
                let types: Vec<&str> = recipe.groups.iter().map(|g| g.ty.as_str()).collect();
                let sums = predicted(&table, &types);
                assert_eq!(size, sums.0, "{case}");
                assert!((kld - sums.1).abs() < 1e-12, "{case}");
                if bytes {
                    assert!(size <= max_bytes, "{case}");
                    assert!((kld - least_kld.unwrap()).abs() < 1e-12, "{case}");
                } else {
                    assert!(kld <= max_kld, "{case}");
                    assert_eq!(size, least_bytes.unwrap(), "{case}");
                }
            }
        }
        assert!(met > 100 && missed > 10, "{met} met, {missed} missed");
    }
}
