# Exact 0/1 knapsack batch solver.
#
# Strategy, chosen per case by instance shape:
#   * every usable item fits      -> sum of values
#   * small capacity / value DP   -> SWAR packed-lane DP: the whole DP table
#     lives in one Python int, one lane per capacity (or per value), and
#     lane-wise max/min is done with guard-bit arithmetic in C-speed
#     big-int operations instead of a Python loop over cells
#   * most other shapes           -> branch and bound sorted by value/weight
#     ratio with an exact integer fractional-knapsack upper bound, under a
#     node cap so a hard instance falls back instead of exploding
#   * fallback                    -> the cheaper SWAR DP, encoded
#     meet-in-the-middle for n <= 34, else a Pareto-frontier merge
# A weight-bucket reduction (for each weight keep only the best
# floor(W / weight) values, the most a solution can ever use) tames the
# many-items tiny-capacity shape before any of the above.

_swar_cache = {}


def _swar_params(lanes, lane_bits, kind):
    key = (lanes, lane_bits, kind)
    params = _swar_cache.get(key)
    if params is None:
        ones = ((1 << (lanes * lane_bits)) - 1) // ((1 << lane_bits) - 1)
        params = (ones, ones << (lane_bits - 1),
                  (1 << (lanes * lane_bits)) - 1, {})
        _swar_cache[key] = params
    return params


def swar_capacity_dp(items, capacity, total_value):
    # dp[c] = best value with weight at most c, packed lane c of one int.
    lane_bits = total_value.bit_length() + 1
    ones, guard, full, weight_cache = _swar_params(capacity + 1, lane_bits,
                                                   "capacity")
    dp = 0
    for weight, value in items:
        entry = weight_cache.get(weight)
        if entry is None:
            if weight:
                high_ones = ones & ~((1 << (weight * lane_bits)) - 1)
            else:
                high_ones = ones
            entry = (weight * lane_bits, high_ones)
            weight_cache[weight] = entry
        shift, high_ones = entry
        # Candidate table: lane c gets dp[c - weight] + value (0 below weight).
        cand = ((dp << shift) & full) + value * high_ones
        # Lane-wise max(dp, cand): guard bit of diff is set exactly in the
        # lanes where cand >= dp, and diff masked to the low lane bits is
        # cand - dp there and 0 elsewhere.
        diff = (cand | guard) - dp
        mask = diff & guard
        mask -= mask >> (lane_bits - 1)
        dp += diff & mask
    return (dp >> (capacity * lane_bits)) & ((1 << lane_bits) - 1)


def swar_value_dp(items, capacity, total_value):
    # dp[x] = least weight achieving value exactly x (capacity + 1 = none).
    inf = capacity + 1
    max_weight = max(weight for weight, _ in items)
    lane_bits = (inf + max_weight).bit_length() + 1
    ones, guard, full, value_cache = _swar_params(total_value + 1, lane_bits,
                                                  ("value", inf))
    dp = inf * ones - inf
    for weight, value in items:
        entry = value_cache.get(value)
        if entry is None:
            high_ones = ones & ~((1 << (value * lane_bits)) - 1)
            entry = (value * lane_bits, high_ones,
                     inf * (ones ^ high_ones))
            value_cache[value] = entry
        shift, high_ones, low_inf = entry
        # Candidate table: lane x gets dp[x - value] + weight (inf below).
        cand = ((dp << shift) & full) + weight * high_ones + low_inf
        # Lane-wise min(dp, cand), the mirror of the capacity update.
        diff = (dp | guard) - cand
        mask = diff & guard
        mask -= mask >> (lane_bits - 1)
        dp -= diff & mask
    answer = 0
    lane_mask = (1 << lane_bits) - 1
    rest = dp
    for value in range(total_value + 1):
        if rest & lane_mask <= capacity:
            answer = value
        rest >>= lane_bits
    return answer


def branch_and_bound(items, capacity, node_cap):
    # Exact search in decreasing value/weight order.  Returns None when the
    # node cap is exceeded, so the caller can fall back to a DP method.
    from bisect import bisect_right

    ordered = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    # The fractional bound is only valid in exact ratio order; float keys
    # can misorder near-equal ratios, so verify and repair if needed.
    for i in range(len(ordered) - 1):
        w1, v1 = ordered[i]
        w2, v2 = ordered[i + 1]
        if v1 * w2 < v2 * w1:
            from functools import cmp_to_key
            ordered.sort(
                key=cmp_to_key(lambda a, b: (b[1] * a[0] > a[1] * b[0])
                               - (b[1] * a[0] < a[1] * b[0])))
            break
    n = len(ordered)
    weights = [weight for weight, _ in ordered]
    values = [value for _, value in ordered]
    prefix_weight = [0] * (n + 1)
    prefix_value = [0] * (n + 1)
    for i in range(n):
        prefix_weight[i + 1] = prefix_weight[i] + weights[i]
        prefix_value[i + 1] = prefix_value[i] + values[i]
    # Greedy fill in ratio order gives the first incumbent.
    best = 0
    room = capacity
    for weight, value in ordered:
        if weight <= room:
            room -= weight
            best += value
    nodes = 0
    stack = [(0, 0, 0)]
    while stack:
        i, used, gained = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if gained > best:
            best = gained
        if i >= n:
            continue
        room = capacity - used
        if room <= 0:
            continue
        # Fractional fill of the remaining room from item i onward: items
        # i..j-1 whole, then a fraction of item j.  Compared against the
        # incumbent in exact integer arithmetic.
        j = bisect_right(prefix_weight, prefix_weight[i] + room, i, n + 1) - 1
        base = gained + prefix_value[j] - prefix_value[i]
        if j < n:
            left = room - (prefix_weight[j] - prefix_weight[i])
            # Prune when even the floored fractional bound cannot beat
            # the incumbent: floor(base + v*left/w) <= best.
            if base <= best and values[j] * left < (best - base + 1) * weights[j]:
                continue
        elif base <= best:
            continue
        stack.append((i + 1, used, gained))
        if weights[i] <= room:
            stack.append((i + 1, used + weights[i], gained + values[i]))
    return best


def meet_in_the_middle(items, capacity, total_value):
    # Subsets encoded as single ints (weight << shift | value) so that
    # enumeration, sorting and pruning all run on plain int lists.
    shift = total_value.bit_length()
    value_mask = (1 << shift) - 1

    def enumerate_half(part):
        subsets = [0]
        for weight, value in part:
            delta = (weight << shift) | value
            limit = ((capacity - weight) << shift) | value_mask
            subsets += [code + delta for code in subsets if code <= limit]
        return subsets

    half = len(items) // 2
    left = enumerate_half(items[:half])
    right = enumerate_half(items[half:])
    right.sort()
    frontier_weights = []
    frontier_values = []
    add_weight = frontier_weights.append
    add_value = frontier_values.append
    best_value = -1
    for code in right:
        value = code & value_mask
        if value > best_value:
            add_weight(code >> shift)
            add_value(value)
            best_value = value
    if len(left) > 4096:
        left.sort()
        pruned = []
        add_pruned = pruned.append
        best_value = -1
        for code in left:
            value = code & value_mask
            if value > best_value:
                add_pruned(code)
                best_value = value
        left = pruned
    from bisect import bisect_right
    return max((code & value_mask)
               + frontier_values[bisect_right(frontier_weights,
                                              capacity - (code >> shift)) - 1]
               for code in left)


def pareto_frontier(items, capacity, total_value):
    # Nondominated (weight, value) pairs, encoded as single ints, merged
    # item by item.  Exact for any shape; used only when nothing cheaper
    # applies.
    from itertools import accumulate

    shift = total_value.bit_length()
    value_mask = (1 << shift) - 1
    frontier = [0]
    for weight, value in items:
        delta = (weight << shift) | value
        limit = ((capacity - weight) << shift) | value_mask
        shifted = [code + delta for code in frontier if code <= limit]
        merged = sorted(frontier + shifted)
        values = [code & value_mask for code in merged]
        running_max = list(accumulate(values, max))
        frontier = [code for code, value, previous
                    in zip(merged, values, [-1] + running_max)
                    if value > previous]
    return frontier[-1] & value_mask


def bucket_reduce(items, capacity):
    # A solution uses at most floor(capacity / w) items of weight w, and
    # then the highest-valued ones, so the rest can be dropped.
    from heapq import nlargest

    buckets = [[] for _ in range(capacity + 1)]
    for weight, value in items:
        buckets[weight].append(value)
    reduced = []
    for weight in range(1, capacity + 1):
        values = buckets[weight]
        if not values:
            continue
        keep = capacity // weight
        if len(values) > keep:
            values = nlargest(keep, values)
        reduced.extend((weight, value) for value in values)
    return reduced


def solve_case(items, capacity):
    # items: usable items only (0 < weight <= capacity, value > 0), and
    # their total weight exceeds the capacity.
    n = len(items)
    if capacity <= 2000 and n > 10 * capacity:
        items = bucket_reduce(items, capacity)
        n = len(items)
    total_value = sum(value for _, value in items)
    # Estimated SWAR cost in microseconds: a fixed per-item overhead plus
    # big-int work proportional to the packed table size in 64-bit limbs.
    cap_bits = total_value.bit_length() + 1
    cap_cost = n * (2.7 + 0.026 * (capacity + 1) * cap_bits / 64)
    # Every usable weight is at most the capacity, which bounds the
    # value-DP lane width closely enough for a cost estimate.
    val_bits = (2 * capacity + 1).bit_length() + 1
    val_cost = n * (2.7 + 0.026 * (total_value + 1) * val_bits / 64)
    cap_feasible = capacity <= 3000000
    val_feasible = total_value <= 3000000
    best_cost = min(cap_cost if cap_feasible else float("inf"),
                    val_cost if val_feasible else float("inf"))
    # Branch and bound wins on most shapes but can explode when values are
    # tiny integers (the bound gap stays within a few units and proving
    # optimality explores everything); the value DP owns that shape.
    value_dp_shape = val_feasible and val_cost <= cap_cost \
        and total_value <= 5 * n and n >= 150
    if best_cost > 250 and n <= 2500 and not value_dp_shape:
        # Node counts are bimodal in practice: successes finish within a
        # few hundred nodes, failures explode.  A modest cap bounds the
        # wasted work before the fallback to roughly two milliseconds.
        node_cap = 2500
        result = branch_and_bound(items, capacity, node_cap)
        if result is not None:
            return result
    if cap_feasible and (not val_feasible or cap_cost <= val_cost):
        return swar_capacity_dp(items, capacity, total_value)
    if val_feasible:
        return swar_value_dp(items, capacity, total_value)
    if n <= 34:
        return meet_in_the_middle(items, capacity, total_value)
    return pareto_frontier(items, capacity, total_value)


def solve(data):
    answers = []
    index = 1
    for _ in range(data[0]):
        count = data[index]
        capacity = data[index + 1]
        index += 2
        weights = data[index:index + 2 * count:2]
        values = data[index + 1:index + 2 * count:2]
        index += 2 * count
        if sum(weights) <= capacity:
            # Everything fits, zero-weight items included.
            answers.append(sum(values))
        elif 0 in weights:
            # Zero-weight items with positive value are always taken.
            base = sum(value for weight, value in zip(weights, values)
                       if weight == 0 and value > 0)
            pairs = [(weight, value) for weight, value
                     in zip(weights, values)
                     if 0 < weight <= capacity and value > 0]
            usable_weight = sum(weight for weight, _ in pairs)
            if usable_weight <= capacity:
                answers.append(base + sum(value for _, value in pairs))
            else:
                answers.append(base + solve_case(pairs, capacity))
        else:
            pairs = [(weight, value) for weight, value
                     in zip(weights, values)
                     if weight <= capacity and value > 0]
            if not pairs:
                answers.append(0)
            elif len(pairs) < count and \
                    sum(weight for weight, _ in pairs) <= capacity:
                answers.append(sum(value for _, value in pairs))
            else:
                answers.append(solve_case(pairs, capacity))
    return answers


def main():
    import os
    # The grader mounts the case at /input and collects /output; the
    # local process driver points these variables at its own directories.
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        name = os.listdir(input_dir)[0]
    except (FileNotFoundError, IndexError):
        # Local fallback only; the grader always provides the case file.
        import sys
        data = list(map(int, sys.stdin.buffer.read().split()))
        sys.stdout.write("\n".join(map(str, solve(data))) + "\n")
        return
    with open(input_dir + "/" + name, "rb") as handle:
        data = list(map(int, handle.read().split()))
    output = "\n".join(map(str, solve(data))) + "\n"
    try:
        with open(output_dir + "/" + name[:-2] + "out", "w") as handle:
            handle.write(output)
    except FileNotFoundError:
        os.makedirs(output_dir, exist_ok=True)
        with open(output_dir + "/" + name[:-2] + "out", "w") as handle:
            handle.write(output)


if __name__ == "__main__":
    main()
