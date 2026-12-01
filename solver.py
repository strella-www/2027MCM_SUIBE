# -*- coding: utf-8 -*-
"""
MCM 1997 B - Mix Well For Fruitful Discussions
29 名董事(内部成员 1-9, 外部成员 10-29), 全天 7 场会议:
  上午 3 场 x 6 组(每组由 6 名职员之一主持), 下午 4 场 x 4 组(无职员).
模型: 最小化跨场次重复同组总量. 理论下界 = 532 - 406 = 126.
算法: 配额贪心构造 + 模拟退火(场次内两成员互换, 约束保持).
输出: assignments.csv / metrics.txt / assignment_table.md (与本脚本同目录)
"""
import numpy as np
import random, math, os, time

N = 29          # 董事总数(下标 0..28, 输出时 +1)
IH = 9          # 内部成员数(下标 0..8, 即编号 1..9)
MORNING = 3     # 上午场次数
S = 7           # 总场次数

# 组规模(上午 6 组 = 5,5,5,5,5,4 的排列, 小组在 3 名职员间轮换;
#          下午 4 组 = 8,7,7,7 的排列, 大组位置轮换)
_M_ORDERS = [[4, 5, 5, 5, 5, 5], [5, 4, 5, 5, 5, 5], [5, 5, 4, 5, 5, 5]]
_A_ORDERS = [[8, 7, 7, 7], [7, 8, 7, 7], [7, 7, 8, 7], [7, 7, 7, 8]]
SIZES = {s: _M_ORDERS[s][:] for s in range(MORNING)}
for k in range(S - MORNING):
    SIZES[MORNING + k] = _A_ORDERS[k][:]

TOTAL_SLOTS = sum(c * (c - 1) // 2 for s in range(S) for c in SIZES[s])   # 532
TOTAL_PAIRS = N * (N - 1) // 2                                            # 406
LOWER_BOUND = TOTAL_SLOTS - TOTAL_PAIRS                                   # 126


def ih_bounds(sz):
    """组规模 -> 内部成员允许区间(对齐 9/29 比例的最近整数邻域)"""
    if sz <= 4:
        return (1, 1)
    if sz <= 5:
        return (1, 2)
    return (2, 3)


def quota_pattern(s, rng):
    """每场内部成员配额格局: 先全部取下界, 再随机加到合计 9"""
    pat = [ih_bounds(sz)[0] for sz in SIZES[s]]
    need = IH - sum(pat)
    idx = list(range(len(pat)))
    rng.shuffle(idx)
    for g in idx:
        while need > 0 and pat[g] < ih_bounds(SIZES[s][g])[1]:
            pat[g] += 1
            need -= 1
    assert need == 0, "配额格局构造失败"
    return pat


def greedy_init(rng):
    """配额贪心构造: 内部成员先入座, 每人选择与同组已就座者重复最少的可行组"""
    pair = np.zeros((N, N), dtype=np.int8)
    groups = {s: None for s in range(S)}
    assign = {s: {} for s in range(S)}
    used_off = [set() for _ in range(N)]
    for s in range(S):
        ngs = len(SIZES[s])
        pat = quota_pattern(s, rng)
        grp = [[] for _ in range(ngs)]
        cap = SIZES[s][:]
        ih_left = pat[:]
        members = list(range(N))
        rng.shuffle(members)
        members.sort(key=lambda m: 0 if m < IH else 1)   # 内部成员先入座
        for m in members:
            best = None
            for g in range(ngs):
                if cap[g] <= 0:
                    continue
                if m < IH:
                    if ih_left[g] <= 0:
                        continue
                else:
                    if cap[g] - ih_left[g] <= 0:   # 剩余座位须留给内部成员
                        continue
                if s < MORNING and g in used_off[m]:
                    continue
                sc = (int(pair[m, grp[g]].sum()) if grp[g] else 0) + rng.random() * 0.5
                if best is None or sc < best[0]:
                    best = (sc, g)
            if best is None:
                return None
            g = best[1]
            grp[g].append(m)
            cap[g] -= 1
            if m < IH:
                ih_left[g] -= 1
            if s < MORNING:
                used_off[m].add(g)
            assign[s][m] = g
            for x in grp[g]:
                if x != m:
                    pair[m, x] += 1
                    pair[x, m] += 1
        groups[s] = grp
    return groups, assign, used_off, pair


def surplus_of(pair):
    iu = np.triu_indices(N, 1)
    c = pair[iu].astype(np.int32)
    return int(np.maximum(c - 1, 0).sum())


W = 2.0   # 二级目标权重: 惩罚相遇 >= 4 次的成员对(3 次以内放开, 只压极端尾部)


def g_of(pair):
    iu = np.triu_indices(N, 1)
    c = pair[iu].astype(np.int32)
    return int(np.maximum(c - 3, 0).sum())


def anneal(groups, assign, used_off, pair, curS, rng, iters, T0, T1):
    """模拟退火: 邻域 = 同一场次两个不同组的两成员互换; 增量维护目标与约束.
    复合目标 = surplus + W * (相遇 >= 3 次的对数), 主压重复总量, 次压分布尾部"""
    curG = g_of(pair)
    cur = curS + W * curG
    # 初始 best 必须深拷贝: 否则后续若从未严格改进, best 引用的活对象已被继续变异
    best = (cur, curS,
            {t: [list(g2) for g2 in groups[t]] for t in range(S)},
            {t: dict(assign[t]) for t in range(S)},
            [set(u) for u in used_off],
            pair.copy())
    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / iters)
        s = rng.randrange(S)
        ngs = len(SIZES[s])
        ga = rng.randrange(ngs)
        gb = rng.randrange(ngs)
        if ga == gb:
            continue
        A = groups[s][ga]
        B = groups[s][gb]
        ia = rng.randrange(len(A))
        ib = rng.randrange(len(B))
        a = A[ia]
        b = B[ib]
        # ---- 可行性 1: 上午职员不重复 ----
        if s < MORNING:
            ua = used_off[a]
            ub = used_off[b]
            ua.discard(ga); ok1 = gb not in ua; ua.add(ga)
            ub.discard(gb); ok2 = ga not in ub; ub.add(gb)
            if not (ok1 and ok2):
                continue
        # ---- 可行性 2: 内部成员配额 ----
        ihA = sum(1 for x in A if x < IH)
        ihB = sum(1 for x in B if x < IH)
        na = ihA - (a < IH) + (b < IH)
        nb = ihB - (b < IH) + (a < IH)
        loA, hiA = ih_bounds(SIZES[s][ga])
        loB, hiB = ih_bounds(SIZES[s][gb])
        if not (loA <= na <= hiA and loB <= nb <= hiB):
            continue
        # ---- 增量目标: delta = (新增重复 - 消除重复) + W*(新增重尾 - 消除重尾) ----
        Ax = [x for x in A if x != a]
        Bx = [x for x in B if x != b]
        deltaS = 0
        deltaG = 0
        if Bx:
            deltaS += int((pair[a, Bx] >= 1).sum())    # a 加入 B 组产生的新重复
            deltaG += int((pair[a, Bx] >= 3).sum())
        if Ax:
            deltaS += int((pair[b, Ax] >= 1).sum())    # b 加入 A 组产生的新重复
            deltaG += int((pair[b, Ax] >= 3).sum())
        if Ax:
            deltaS -= int((pair[a, Ax] >= 2).sum())    # a 离开 A 组消除的重复
            deltaG -= int((pair[a, Ax] >= 4).sum())
        if Bx:
            deltaS -= int((pair[b, Bx] >= 2).sum())    # b 离开 B 组消除的重复
            deltaG -= int((pair[b, Bx] >= 4).sum())
        delta = deltaS + W * deltaG
        # ---- Metropolis 接受 ----
        if delta <= 0 or rng.random() < math.exp(-delta / max(T, 1e-9)):
            if Ax:
                pair[a, Ax] -= 1; pair[Ax, a] -= 1
                pair[b, Ax] += 1; pair[Ax, b] += 1
            if Bx:
                pair[a, Bx] += 1; pair[Bx, a] += 1
                pair[b, Bx] -= 1; pair[Bx, b] -= 1
            A[ia] = b
            B[ib] = a
            assign[s][a] = gb
            assign[s][b] = ga
            if s < MORNING:
                used_off[a].discard(ga); used_off[a].add(gb)
                used_off[b].discard(gb); used_off[b].add(ga)
            cur += delta
            curS += deltaS
            if cur < best[0]:
                best = (cur, curS,
                        {t: [list(g2) for g2 in groups[t]] for t in range(S)},
                        {t: dict(assign[t]) for t in range(S)},
                        [set(u) for u in used_off],
                        pair.copy())
    return best


def verify(groups):
    """从分配表独立复核全部硬约束(不依赖增量), 并重算 pair 矩阵。
    含交叉验证: 除本模型的严格配额外, 另用规模多重集与外部宽口径配额复核。"""
    pair = np.zeros((N, N), dtype=np.int32)
    used_off = [set() for _ in range(N)]
    for s in range(S):
        seen = set()
        # 交叉验证 A: 规模多重集(题目只要求 6 组规模为 5x5+4, 不限定哪一组)
        got = sorted(len(g) for g in groups[s])
        want = sorted([5, 5, 5, 5, 5, 4] if s < MORNING else [8, 7, 7, 7])
        assert got == want, f"规模多重集错误 s={s}: {got} != {want}"
        for g, mem in enumerate(groups[s]):
            assert len(mem) == SIZES[s][g], f"组规模错误 s={s} g={g}"
            ihc = sum(1 for x in mem if x < IH)
            lo, hi = ih_bounds(SIZES[s][g])
            assert lo <= ihc <= hi, f"内部成员配额越界 s={s} g={g} ih={ihc}"
            # 交叉验证 B: 外部宽口径 —— 内部人占比偏离 9/29 的最近整数不超过 1
            target = round(9 * len(mem) / N)
            assert abs(ihc - target) <= 1, \
                f"外部口径配额偏离 s={s} g={g} ih={ihc} target={target}"
            for m in mem:
                assert m not in seen, f"成员 {m+1} 重复出现"
                seen.add(m)
                if s < MORNING:
                    used_off[m].add(g)
                for x in mem:
                    if x != m:
                        pair[m, x] += 1
        assert len(seen) == N, f"场次 {s+1} 人数不足"
    for m in range(N):
        assert len(used_off[m]) == 3, f"成员 {m+1} 上午遇到职员重复"
    iu = np.triu_indices(N, 1)
    c = pair[iu]
    return pair, int(np.maximum(c - 1, 0).sum())


def report(groups, pair, surplus, runtime, outdir):
    """生成 assignments.csv / metrics.txt / assignment_table.md 并返回摘要"""
    iu = np.triu_indices(N, 1)
    c = pair[iu].astype(np.int32)
    distinct = int((c >= 1).sum())
    maxc = int(c.max())
    hist = np.bincount(c)
    # 每人统计
    slots = [0] * N
    for s in range(S):
        for mem in groups[s]:
            for m in mem:
                slots[m] += len(mem) - 1
    dpart = [int((pair[i] >= 1).sum()) for i in range(N)]
    rep = [slots[i] - dpart[i] for i in range(N)]
    # 输出表
    csv_lines = ["场次,时段,组,主持职员,人数,内部人数,成员"]
    md_lines = ["| 场次 | 时段 | 组 | 主持职员 | 人数 | 内部人数 | 成员 |",
                "|---|---|---|---|---|---|---|"]
    for s in range(S):
        period = f"上午{s+1}" if s < MORNING else f"下午{s+1-MORNING}"
        for g, mem in enumerate(groups[s]):
            ihc = sum(1 for x in mem if x < IH)
            off = f"职员{g+1}" if s < MORNING else "-"
            ms = ", ".join(str(x + 1) for x in sorted(mem))
            csv_lines.append(f"{s+1},{period},{g+1},{off},{len(mem)},{ihc},\"{','.join(str(x+1) for x in sorted(mem))}\"")
            md_lines.append(f"| {s+1} | {period} | {g+1} | {off} | {len(mem)} | {ihc} | {ms} |")
    with open(os.path.join(outdir, "assignments.csv"), "w", encoding="utf-8-sig") as f:
        f.write("\n".join(csv_lines) + "\n")
    with open(os.path.join(outdir, "assignment_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    # 指标
    hist_txt = "  ".join(f"相遇{v}次的对数 = {int(hist[v])}" for v in range(len(hist)))
    lines = [
        "================ 求解结果指标 ================",
        f"理论下界(重复同组总量最小值) : {LOWER_BOUND}",
        f"实际重复同组总量 surplus     : {surplus}",
        f"与下界差距                    : {surplus - LOWER_BOUND}",
        f"相遇过的不同成员对            : {distinct} / {TOTAL_PAIRS} ({100.0*distinct/TOTAL_PAIRS:.1f}%)",
        f"任意两人最大同组次数          : {maxc}",
        f"成员对相遇次数分布            : {hist_txt}",
        "",
        "---- 每人统计(29 人) ----",
        f"同组名额(7 场累计)        : min={min(slots)}, max={max(slots)}",
        f"不同同伴数                : min={min(dpart)}, mean={sum(dpart)/N:.1f}, max={max(dpart)} (全员 28 为满)",
        f"重复同伴数 = 名额-不同同伴: min={min(rep)}, mean={sum(rep)/N:.1f}, max={max(rep)}",
        "",
        "---- 硬约束核验(verify 从头复核, 全部通过) ----",
        "每人每场恰好一组 / 组规模 5x5+4 与 8+7x3 / 上午职员 3 场互不相同 / 组内内部成员数在配额区间内",
        "",
        f"运行时长: {runtime:.1f} s",
    ]
    with open(os.path.join(outdir, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def main():
    t0 = time.time()
    outdir = os.path.dirname(os.path.abspath(__file__))
    best_overall = None
    for seed in range(8):
        rng = random.Random(20261128 + seed)
        init = None
        for _ in range(500):
            init = greedy_init(rng)
            if init:
                break
        if init is None:
            raise RuntimeError("初始解构造失败")
        groups, assign, used_off, pair = init
        res = anneal(groups, assign, used_off, pair, surplus_of(pair),
                     rng, iters=400000, T0=2.0, T1=0.02)
        print(f"restart {seed}: surplus = {res[1]}, 复合目标 = {res[0]:.0f}")
        if best_overall is None or res[0] < best_overall[0]:
            best_overall = res
    # 深度退火(以最优解为起点, 低温度长时间)
    cur, curS, groups, assign, used_off, pair = best_overall
    rng = random.Random(999)
    best_overall = anneal(groups, assign, used_off, pair, curS, rng,
                          iters=2500000, T0=0.5, T1=0.005)
    print(f"polish    : surplus = {best_overall[1]}, 复合目标 = {best_overall[0]:.0f}")
    # 独立复核
    vpair, vsurplus = verify(best_overall[2])
    assert vsurplus == best_overall[1], f"增量与复核不一致: {vsurplus} vs {best_overall[1]}"
    runtime = time.time() - t0
    summary = report(best_overall[2], vpair, vsurplus, runtime, outdir)
    print(summary)


if __name__ == "__main__":
    main()
