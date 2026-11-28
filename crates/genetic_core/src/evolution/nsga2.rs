use std::cmp::Ordering;

#[inline]
pub fn dominates(a: &[f64], b: &[f64]) -> bool {
    let mut strictly_better = false;
    for (va, vb) in a.iter().zip(b.iter()) {
        if va > vb {
            return false;
        }
        if va < vb {
            strictly_better = true;
        }
    }
    strictly_better
}

pub fn fast_non_dominated_sort(objectives: &[Vec<f64>]) -> Vec<Vec<usize>> {
    let n = objectives.len();
    if n == 0 {
        return Vec::new();
    }
    let mut dominated_by = vec![Vec::<usize>::new(); n];
    let mut domination_count = vec![0usize; n];
    let mut fronts = vec![Vec::<usize>::new()];

    for p in 0..n {
        for q in (p + 1)..n {
            if dominates(&objectives[p], &objectives[q]) {
                dominated_by[p].push(q);
                domination_count[q] += 1;
            } else if dominates(&objectives[q], &objectives[p]) {
                dominated_by[q].push(p);
                domination_count[p] += 1;
            }
        }
        if domination_count[p] == 0 {
            fronts[0].push(p);
        }
    }

    let mut i = 0;
    while !fronts[i].is_empty() {
        let mut next_front = Vec::new();
        for &p in &fronts[i] {
            for &q in &dominated_by[p] {
                domination_count[q] -= 1;
                if domination_count[q] == 0 {
                    next_front.push(q);
                }
            }
        }
        i += 1;
        fronts.push(next_front);
    }
    if fronts.last().map_or(false, |f| f.is_empty()) {
        fronts.pop();
    }
    fronts
}

pub fn crowding_distance(objectives: &[Vec<f64>], front: &[usize]) -> Vec<f64> {
    let k = front.len();
    let mut dists = vec![0.0f64; k];
    if k <= 2 {
        return vec![f64::INFINITY; k];
    }
    let m = objectives[front[0]].len();
    for obj_idx in 0..m {
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| {
            objectives[front[a]][obj_idx]
                .partial_cmp(&objectives[front[b]][obj_idx])
                .unwrap_or(Ordering::Equal)
        });
        dists[order[0]] = f64::INFINITY;
        dists[order[k - 1]] = f64::INFINITY;
        let min_v = objectives[front[order[0]]][obj_idx];
        let max_v = objectives[front[order[k - 1]]][obj_idx];
        let span = max_v - min_v;
        if span > 1e-12 {
            for pos in 1..(k - 1) {
                if dists[order[pos]].is_finite() {
                    let prev_v = objectives[front[order[pos - 1]]][obj_idx];
                    let next_v = objectives[front[order[pos + 1]]][obj_idx];
                    dists[order[pos]] += (next_v - prev_v) / span;
                }
            }
        }
    }
    dists
}

pub fn assign_ranks_and_crowding(objectives: &[Vec<f64>]) -> (Vec<Vec<usize>>, Vec<usize>, Vec<f64>) {
    let n = objectives.len();
    let fronts = fast_non_dominated_sort(objectives);
    let mut ranks = vec![usize::MAX; n];
    let mut crowding = vec![0.0f64; n];
    for (rank, front) in fronts.iter().enumerate() {
        let dists = crowding_distance(objectives, front);
        for (&idx, &d) in front.iter().zip(dists.iter()) {
            ranks[idx] = rank;
            crowding[idx] = d;
        }
    }
    (fronts, ranks, crowding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pareto_non_domination() {
        let objs = vec![
            vec![1.0, 5.0],
            vec![2.0, 2.0],
            vec![5.0, 1.0],
            vec![3.0, 3.0], // dominated by [2, 2]
        ];
        let fronts = fast_non_dominated_sort(&objs);
        assert_eq!(fronts.len(), 2);
        assert_eq!(fronts[0], vec![0, 1, 2]);
        assert_eq!(fronts[1], vec![3]);
        for &a in &fronts[0] {
            for &b in &fronts[0] {
                assert!(!dominates(&objs[a], &objs[b]));
            }
        }
    }
}
