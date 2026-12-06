//! PP-DocLayoutV4's reading-order decode (transformers' `PPDocLayoutV4ImageProcessor._decode_reading_order`, after
//! PaddleX): the successor logits form a "directly precedes" graph, made acyclic by dropping the weakest edge of the
//! first depth-first cycle until none is left, split into connected components, each sorted topologically with ties
//! broken by relative-order votes; components are laid out by their mean vote.

/// Pairwise scores over the kept boxes, row-major `n * n`.
pub struct OrderScores<'a> {
    pub n: usize,
    /// `relative[i * n + j] > 0`: box `i` reads before box `j`.
    pub relative: &'a [f32],
    /// `successor[i * n + j] > 0`: box `j` directly follows box `i`.
    pub successor: &'a [f32],
}

// a directed edge and its successor logit, in the order the reference's dict holds them
type Edge = ((usize, usize), f32);

// the first cycle a depth-first walk meets, nodes by index and neighbours in edge order
fn find_cycle(n: usize, edges: &[Edge]) -> Option<Vec<usize>> {
    let mut graph = vec![Vec::new(); n];
    for &((from, to), _) in edges {
        graph[from].push(to);
    }
    let mut visited = vec![false; n];
    let mut on_path = vec![false; n];
    let mut path = Vec::new();
    // an explicit stack of (node, next neighbour to try), as the reference recurses
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut stack = vec![(start, 0usize)];
        visited[start] = true;
        on_path[start] = true;
        path.push(start);
        while let Some(top) = stack.last_mut() {
            let (node, next) = *top;
            if let Some(&neighbor) = graph[node].get(next) {
                top.1 += 1;
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    on_path[neighbor] = true;
                    path.push(neighbor);
                    stack.push((neighbor, 0));
                } else if on_path[neighbor] {
                    let from = path
                        .iter()
                        .position(|&p| p == neighbor)
                        .expect("on the path");
                    return Some(path[from..].to_vec());
                }
            } else {
                stack.pop();
                path.pop();
                on_path[node] = false;
            }
        }
    }
    None
}

fn remove_cycles(n: usize, mut edges: Vec<Edge>) -> Vec<(usize, usize)> {
    while let Some(cycle) = find_cycle(n, &edges) {
        let weight = |pair: (usize, usize)| {
            edges
                .iter()
                .find(|(e, _)| *e == pair)
                .map(|&(_, w)| w)
                .expect("a cycle's edges are graph edges")
        };
        // the first of equally weak edges, in the cycle's own order
        let mut weakest = (cycle[0], cycle[1 % cycle.len()]);
        for k in 1..cycle.len() {
            let pair = (cycle[k], cycle[(k + 1) % cycle.len()]);
            if weight(pair) < weight(weakest) {
                weakest = pair;
            }
        }
        edges.retain(|(e, _)| *e != weakest);
    }
    edges.into_iter().map(|(e, _)| e).collect()
}

// the undirected view's components, numbered by their lowest node as scipy labels them
fn components(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &(a, b) in edges {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut slot = vec![usize::MAX; n];
    for node in 0..n {
        let r = root(&mut parent, node);
        if slot[r] == usize::MAX {
            slot[r] = groups.len();
            groups.push(Vec::new());
        }
        groups[slot[r]].push(node);
    }
    groups
}

// Kahn's sort; among ready nodes the one with the highest summed `scores[node][other ready]`, then the lower index
fn topological_sort(n: usize, edges: &[(usize, usize)], scores: &[f32]) -> Vec<usize> {
    let mut in_degree = vec![0usize; n];
    let mut graph = vec![Vec::new(); n];
    for &(i, j) in edges {
        graph[i].push(j);
        in_degree[j] += 1;
    }
    let mut candidates: Vec<usize> = (0..n).filter(|&node| in_degree[node] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while !candidates.is_empty() {
        let best = if candidates.len() == 1 {
            candidates[0]
        } else {
            let mut best: Option<(usize, f32)> = None;
            for &c in &candidates {
                let score: f32 = candidates
                    .iter()
                    .filter(|&&o| o != c)
                    .map(|&o| scores[c * n + o])
                    .sum();
                let better = match best {
                    None => true,
                    Some((b, s)) => score > s || (score == s && c < b),
                };
                if better {
                    best = Some((c, score));
                }
            }
            best.expect("candidates is not empty").0
        };
        candidates.retain(|&c| c != best);
        order.push(best);
        for &next in &graph[best] {
            in_degree[next] -= 1;
            if in_degree[next] == 0 {
                candidates.push(next);
            }
        }
    }
    // a cycle left over would strand nodes: the reference appends them in index order
    if order.len() < n {
        let mut placed = vec![false; n];
        for &node in &order {
            placed[node] = true;
        }
        order.extend((0..n).filter(|&node| !placed[node]));
    }
    order
}

fn sigmoid(x: f32) -> f32 {
    // the reference's stable form: the successor diagonal's -1e4 would overflow exp(-x)
    let e = (-x.abs()).exp();
    if x >= 0. { 1. / (1. + e) } else { e / (1. + e) }
}

/// Each box's 0-based reading rank.
pub fn decode_reading_order(scores: &OrderScores<'_>) -> Vec<usize> {
    let n = scores.n;
    if n <= 1 {
        return vec![0; n];
    }
    let mut edges = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let w = scores.successor[i * n + j];
            if i != j && w > 0. {
                edges.push(((i, j), w));
            }
        }
    }
    let dag = remove_cycles(n, edges);
    let relative: Vec<f32> = (0..n * n)
        .map(|k| {
            if k / n == k % n {
                0.
            } else {
                sigmoid(scores.relative[k])
            }
        })
        .collect();
    let votes: Vec<f32> = (0..n)
        .map(|j| (0..n).map(|i| relative[i * n + j]).sum())
        .collect();

    let mut ordered: Vec<(f32, Vec<usize>)> = components(n, &dag)
        .into_iter()
        .map(|nodes| {
            let mean = nodes.iter().map(|&k| votes[k]).sum::<f32>() / nodes.len() as f32;
            if nodes.len() == 1 {
                return (mean, nodes);
            }
            let m = nodes.len();
            let local = |node: usize| nodes.binary_search(&node).ok();
            let local_edges: Vec<(usize, usize)> = dag
                .iter()
                .filter_map(|&(i, j)| Some((local(i)?, local(j)?)))
                .collect();
            let local_scores: Vec<f32> = (0..m * m)
                .map(|k| relative[nodes[k / m] * n + nodes[k % m]])
                .collect();
            let order = topological_sort(m, &local_edges, &local_scores);
            (mean, order.into_iter().map(|k| nodes[k]).collect())
        })
        .collect();
    // stable, so components with equal votes keep their numbering
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut ranks = vec![0; n];
    for (rank, &node) in ordered.iter().flat_map(|(_, c)| c).enumerate() {
        ranks[node] = rank;
    }
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks(n: usize, relative: &[f32], successor: &[f32]) -> Vec<usize> {
        decode_reading_order(&OrderScores {
            n,
            relative,
            successor,
        })
    }

    #[test]
    fn a_successor_chain_sets_the_order() {
        // 2 -> 0 -> 1, against relative votes that say the opposite
        let mut successor = vec![-5f32; 9];
        successor[2 * 3] = 3.;
        successor[1] = 3.;
        let relative = vec![0f32; 9];
        assert_eq!(ranks(3, &relative, &successor), vec![1, 2, 0]);
    }

    #[test]
    fn the_weakest_edge_of_a_cycle_goes() {
        // 0 -> 1 -> 2 -> 0, the 2 -> 0 edge weakest: 0, 1, 2
        let mut successor = vec![-5f32; 9];
        successor[1] = 4.;
        successor[3 + 2] = 3.;
        successor[2 * 3] = 0.5;
        assert_eq!(ranks(3, &[0f32; 9], &successor), vec![0, 1, 2]);
    }

    #[test]
    fn components_follow_their_votes() {
        // no successor edges: each box its own component, laid out by how much the others precede it
        let n = 3;
        let mut relative = vec![0f32; n * n];
        // box 1 reads first, then 2, then 0: relative[i][j] > 0 when i reads before j
        let before = |i: usize, j: usize, r: &mut Vec<f32>| {
            r[i * n + j] = 6.;
            r[j * n + i] = -6.;
        };
        before(1, 2, &mut relative);
        before(1, 0, &mut relative);
        before(2, 0, &mut relative);
        assert_eq!(ranks(n, &relative, &vec![-5f32; n * n]), vec![2, 0, 1]);
    }

    #[test]
    fn ready_nodes_break_ties_by_relative_score() {
        // 0 -> 2 and 1 -> 2 (one component): 0 and 1 both ready, 1 reads before 0
        let n = 3;
        let mut successor = vec![-5f32; n * n];
        successor[2] = 2.;
        successor[n + 2] = 2.;
        let mut relative = vec![0f32; n * n];
        relative[n] = 5.;
        relative[1] = -5.;
        assert_eq!(ranks(n, &relative, &successor), vec![1, 0, 2]);
    }
}
