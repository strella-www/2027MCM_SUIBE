# -*- coding: utf-8 -*-
"""
第 7 节: 临时变动(取消/空降)的最小扰动增量修复算法
基解: assignments.csv (solver.py 的输出, 29 人 7 场分组)
扰动: 取消集合 C(临时缺席) / 空降集合 A(临时到场)
目标: 字典序 —— 先最小化改动人次(原名单尽量不动), 再最小化相遇指标退化
硬约束: 调整后组规模均衡(差<=1) / 内部成员配额按新比例取整界 / 上午职员互异
流程: 重算目标规模与配额界 -> 删员 -> 插员 -> 削峰填谷迁移 -> 配额交换 -> 独立复核
输出: adjust_results.txt
"""
import numpy as np
import random, time, os, math, csv
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
S_MOR, S_ALL = 3, 7
N0, IH0 = 29, 9
NGROUPS = {s: (6 if s < S_MOR else 4) for s in range(S_ALL)}


# ---------------- 基解加载 ----------------
def load_base(path):
    groups = {s: [[] for _ in range(NGROUPS[s])] for s in range(S_ALL)}
    with open(path, encoding="utf-8-sig") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            s = int(r[0]) - 1
            g = int(r[2]) - 1
            groups[s][g] = [int(x) - 1 for x in r[6].split(",")]
    for s in range(S_ALL):
        assert all(groups[s][g] is not None for g in range(NGROUPS[s]))
        assert sum(len(gg) for gg in groups[s]) == N0
    return groups


def pair_matrix(groups, D):
    P = np.zeros((D, D), dtype=np.int32)
    for s in range(S_ALL):
        for mem in groups[s]:
            for a, b in combinations(mem, 2):
                P[a, b] += 1
                P[b, a] += 1
    return P


def metrics(groups, D, M):
    P = pair_matrix(groups, D)
    iu = np.triu_indices(D, 1)
    # 只统计在场成员(前 M 个 id 中实际出席的全体 = 出席集合)
    c = P[iu]
    distinct = int((c >= 1).sum())
    slots = int(c.sum())
    surplus = slots - distinct
    total_pairs = M * (M - 1) // 2
    return dict(distinct=distinct, total=total_pairs, gap=total_pairs - distinct,
                surplus=surplus, maxc=int(c.max()) if len(c) else 0)


# ---------------- 修复器 ----------------
class Repairer:
    def __init__(self, groups0, cancelled, added, rng):
        """added: [(new_id, is_inhouse)]"""
        self.rng = rng
        self.cancelled = set(cancelled)
        self.added = list(added)
        self.is_ih = {i: (i < IH0) for i in range(N0)}
        for nid, ih in self.added:
            self.is_ih[nid] = ih
        self.attendees = sorted((set(range(N0)) - self.cancelled) | {a[0] for a in self.added})
        self.M = len(self.attendees)
        self.D = N0 + len(self.added)
        # 当前分组 = 基解去掉取消者
        self.groups = {s: [[x for x in g if x not in self.cancelled]
                            for g in groups0[s]] for s in range(S_ALL)}
        # 上午各场的组号按场次记录为列表: 集合表示在出现重复时坍缩丢信息, 回滚不可逆
        self.m_off = {m: [None, None, None] for m in self.attendees}
        for s in range(S_MOR):
            for g, mem in enumerate(self.groups[s]):
                for m in mem:
                    self.m_off[m][s] = g
        # 相遇矩阵(增量维护)
        self.P = pair_matrix(self.groups, self.D)
        # 基线指派(用于改动统计)
        self.base_assign = {s: {} for s in range(S_ALL)}
        for s in range(S_ALL):
            for g, mem in enumerate(groups0[s]):
                for m in mem:
                    self.base_assign[s][m] = g

    def off_conflict(self, m, s, g):
        """成员 m 在场次 s 移入组 g 是否与其余上午场的职员冲突"""
        return any(j != s and self.m_off[m][j] == g for j in range(S_MOR))

    # ---- 目标规模 / 配额界 ----
    def targets(self, s):
        G = NGROUPS[s]
        q, r = divmod(self.M, G)
        tgt = [q + 1] * r + [q] * (G - r)
        # 大组配大组: 当前人多的组拿大目标, 最小化迁移量
        order = sorted(range(G), key=lambda g: -len(self.groups[s][g]))
        t = [0] * G
        for i, g in enumerate(order):
            t[g] = tgt[i]
        return t

    def quota_bounds(self, s, t):
        G = NGROUPS[s]
        IHs = sum(1 for m in self.attendees if self.is_ih[m])
        lo, hi = [], []
        for g in range(G):
            ideal = IHs * t[g] / self.M
            lo.append(int(math.floor(ideal)))
            hi.append(int(math.ceil(ideal)))
        while sum(lo) > IHs:                      # 下界和超了 -> 降最大下界
            g = lo.index(max(lo))
            lo[g] -= 1
        while sum(hi) < IHs:                      # 上界和不够 -> 升最小上界
            g = hi.index(min(hi))
            hi[g] += 1
        return lo, hi, IHs

    def ihc(self, s, g):
        return sum(1 for x in self.groups[s][g] if self.is_ih[x])

    # ---- 阶段 A: 空降者插位(优先欠员组; 允许临时超额, 由重平衡阶段消化) ----
    def phase_insert(self, t):
        new_ids = [a for a, _ in self.added]
        new_ids.sort(key=lambda m: (0 if self.is_ih[m] else 1, self.rng.random()))
        for m in new_ids:
            for s in range(S_ALL):
                t_s = t[s]
                best = None
                for g in range(NGROUPS[s]):
                    if s < S_MOR and self.off_conflict(m, s, g):
                        continue
                    room = t_s[g] - len(self.groups[s][g])
                    ihc_ = self.ihc(s, g)
                    if self.is_ih[m]:
                        # 允许临时超上界 1, 交给配额交换阶段修复
                        if ihc_ + 1 > self.quota_hi[s][g] + 1:
                            continue
                    elif room >= 1:
                        # 外部入座不得挤占内部配额预留位
                        deficit = max(0, self.quota_lo[s][g] - ihc_)
                        if room - 1 < deficit:
                            continue
                    pref = 0 if room >= 1 else 1000     # 优先欠员组
                    cost = pref + int(self.P[m, self.groups[s][g]].sum())
                    key = (cost, self.rng.random())
                    if best is None or key < best[0]:
                        best = (key, g)
                assert best is not None, f"插位失败 m={m} s={s}"
                g = best[1]
                for x in self.groups[s][g]:
                    self.P[m, x] += 1
                    self.P[x, m] += 1
                self.groups[s][g].append(m)
                if s < S_MOR:
                    self.m_off[m][s] = g

    # ---- 阶段 B: 削峰填谷(任意超员组 -> 任意欠员组迁移) ----
    def phase_rebalance(self, t_s, s, lo, hi):
        moved = False
        while True:
            over = [g for g in range(NGROUPS[s]) if len(self.groups[s][g]) > t_s[g]]
            under = [g for g in range(NGROUPS[s]) if len(self.groups[s][g]) < t_s[g]]
            if not over or not under:
                return moved
            best = None
            for O in over:
                for U in under:
                    for m in self.groups[s][O]:
                        # 职员约束
                        if s < S_MOR and self.off_conflict(m, s, U):
                            continue
                        # 配额约束
                        ihO, ihU = self.ihc(s, O), self.ihc(s, U)
                        if not (lo[O] <= ihO - (1 if self.is_ih[m] else 0) <= hi[O]):
                            continue
                        if not (lo[U] <= ihU + (1 if self.is_ih[m] else 0) <= hi[U]):
                            continue
                        cost = int(self.P[m, self.groups[s][U]].sum()) - int(self.P[m, self.groups[s][O]].sum())
                        key = (cost, self.rng.random())
                        if best is None or key < best[0]:
                            best = (key, m, O, U)
            if best is None:
                return moved          # 无可行迁移, 交给配额阶段处理
            _, m, O, U = best
            self.apply_move(s, m, O, U)
            moved = True

    def apply_move(self, s, m, O, U):
        for x in self.groups[s][O]:
            if x != m:
                self.P[m, x] -= 1
                self.P[x, m] -= 1
        for y in self.groups[s][U]:
            self.P[m, y] += 1
            self.P[y, m] += 1
        self.groups[s][O].remove(m)
        self.groups[s][U].append(m)
        if s < S_MOR:
            self.m_off[m][s] = U

    # ---- 阶段 C: 配额修复(内部/外部互换, 尺寸不变) ----
    def phase_quota(self, s, lo, hi):
        """广义供需: 超上限组优先作为让渡方, 低于下限组优先作为接收方;
        单边违规时, 与 仍可让渡/仍可接收 的组交换, 每次交换严格减少总违规量"""
        moved = False
        G = NGROUPS[s]
        while True:
            ihcs = [self.ihc(s, g) for g in range(G)]
            overq = [g for g in range(G) if ihcs[g] > hi[g]]
            underq = [g for g in range(G) if ihcs[g] < lo[g]]
            if not overq and not underq:
                return moved
            Xs = overq if overq else [g for g in range(G) if ihcs[g] - 1 >= lo[g]]
            Ys = underq if underq else [g for g in range(G) if ihcs[g] + 1 <= hi[g]]
            best = None
            for X in Xs:
                for Y in Ys:
                    if X == Y:
                        continue
                    for a in self.groups[s][X]:
                        if not self.is_ih[a]:
                            continue
                        for b in self.groups[s][Y]:
                            if self.is_ih[b]:
                                continue
                            ok = True
                            if s < S_MOR:
                                if self.off_conflict(a, s, Y):
                                    ok = False
                                if self.off_conflict(b, s, X):
                                    ok = False
                            if not ok:
                                continue
                            # 交换后两端配额均须合法
                            if not (lo[X] <= ihcs[X] - 1 <= hi[X]):
                                continue
                            if not (lo[Y] <= ihcs[Y] + 1 <= hi[Y]):
                                continue
                            Ax = [x for x in self.groups[s][X] if x != a]
                            By = [y for y in self.groups[s][Y] if y != b]
                            cost = (int(self.P[a, By].sum()) - int(self.P[a, Ax].sum())
                                    + int(self.P[b, Ax].sum()) - int(self.P[b, By].sum()))
                            key = (cost, self.rng.random())
                            if best is None or key < best[0]:
                                best = (key, a, b, X, Y)
            if best is None:
                return moved
            _, a, b, X, Y = best
            self.apply_swap(s, a, b, X, Y)
            moved = True

    def apply_swap(self, s, a, b, X, Y):
        Ax = [x for x in self.groups[s][X] if x != a]
        By = [y for y in self.groups[s][Y] if y != b]
        for x in Ax:
            self.P[a, x] -= 1; self.P[x, a] -= 1
            self.P[b, x] += 1; self.P[x, b] += 1
        for y in By:
            self.P[a, y] += 1; self.P[y, a] += 1
            self.P[b, y] -= 1; self.P[y, b] -= 1
        self.groups[s][X].remove(a)
        self.groups[s][Y].remove(b)
        self.groups[s][X].append(b)
        self.groups[s][Y].append(a)
        if s < S_MOR:
            self.m_off[a][s] = Y
            self.m_off[b][s] = X

    # ---- 违规量统计(动态模式: 不绑定固定组目标, 组标签可换) ----
    def violation(self):
        v = 0
        for s in range(S_ALL):
            G = NGROUPS[s]
            q, r = divmod(self.M, G)
            IHs = sum(1 for m in self.attendees if self.is_ih[m])
            for g in range(G):
                sz = len(self.groups[s][g])
                v += max(0, sz - (q + 1)) + max(0, q - sz)      # 规模偏离平衡模式
                ideal = IHs * sz / self.M
                lo, hi = int(math.floor(ideal)), int(math.ceil(ideal))
                ihc_ = self.ihc(s, g)
                v += max(0, lo - ihc_) + max(0, ihc_ - hi)       # 配额出盒
        for m in self.attendees:
            v += 3 - len(set(x for x in self.m_off[m] if x is not None))  # 上午职员重复度
        return v

    def snapshot(self):
        return ({s: [list(g) for g in self.groups[s]] for s in range(S_ALL)},
                {m: list(u) for m, u in self.m_off.items()},
                self.P.copy())

    def restore(self, snap):
        gr, uo, P = snap
        self.groups = {s: [list(g) for g in gr[s]] for s in range(S_ALL)}
        self.m_off = {m: list(u) for m, u in uo.items()}
        self.P = P.copy()

    # ---- 微型退火修复: 清理贪心阶段的残留违规 ----
    # 目标为字典序: 先清零违规(权重 10), 再压改动人次(权重 2), 末压相遇代价(权重 0.05)
    # 每 5000 步回优重启: 找到可行解后回头继续压缩改动, 防止游走过远
    def mini_repair(self, iters=30000):
        def base_g(m, s):
            return self.base_assign[s].get(m) if m < N0 and m not in self.cancelled else None

        def dch_move(m, s, ga, gb):
            bg = base_g(m, s)
            return (bg == gb) - (bg == ga)      # 回到原位 -1, 离开原位 +1

        V = self.violation()
        ch = len(self.changes())
        best = (V, ch, self.snapshot())
        for it in range(iters):
            if it % 5000 == 4999 and best[0] == 0:
                self.restore(best[2])
                V, ch = best[0], best[1]        # 回优重启, 继续压改动
            T = 2.0 * (0.05 / 2.0) ** (it / iters)
            s = self.rng.randrange(S_ALL)
            G = NGROUPS[s]
            ga, gb = self.rng.randrange(G), self.rng.randrange(G)
            if ga == gb:
                continue
            A, B = self.groups[s][ga], self.groups[s][gb]
            if not A:
                continue
            if self.rng.random() < 0.5 and A and B:
                ia, ib = self.rng.randrange(len(A)), self.rng.randrange(len(B))
                a, b = A[ia], B[ib]
                Ax = [x for x in A if x != a]
                By = [y for y in B if y != b]
                pc = ((int(self.P[a, By].sum()) if By else 0) - (int(self.P[a, Ax].sum()) if Ax else 0)
                      + (int(self.P[b, Ax].sum()) if Ax else 0) - (int(self.P[b, By].sum()) if By else 0))
                dch = dch_move(a, s, ga, gb) + dch_move(b, s, gb, ga)
                self.apply_swap(s, a, b, ga, gb)
                V2 = self.violation()
                delta = 10 * (V2 - V) + 2 * dch + 0.05 * pc
                if delta <= 0 or self.rng.random() < math.exp(-delta / max(T, 1e-9)):
                    V, ch = V2, ch + dch
                    if (V, ch) < best[:2]:
                        best = (V, ch, self.snapshot())
                else:
                    self.apply_swap(s, a, b, gb, ga)   # 回滚
            else:
                ia = self.rng.randrange(len(A))
                a = A[ia]
                Ax = [x for x in A if x != a]
                pc = int(self.P[a, self.groups[s][gb]].sum()) - (int(self.P[a, Ax].sum()) if Ax else 0)
                dch = dch_move(a, s, ga, gb)
                self.apply_move(s, a, ga, gb)
                V2 = self.violation()
                delta = 10 * (V2 - V) + 2 * dch + 0.05 * pc
                if delta <= 0 or self.rng.random() < math.exp(-delta / max(T, 1e-9)):
                    V, ch = V2, ch + dch
                    if (V, ch) < best[:2]:
                        best = (V, ch, self.snapshot())
                else:
                    self.apply_move(s, a, gb, ga)   # 回滚
        self.restore(best[2])
        return best[0]

    # ---- 确定性回位压缩: 与基解原组内成员交换, 只接受改动人次严格下降且可行性不破的交换 ----
    def compress_changes(self):
        for _ in range(200):
            improved = False
            for s in range(S_ALL):
                pos = {m: g for g, mem in enumerate(self.groups[s]) for m in mem}
                for m, g in list(pos.items()):
                    if m >= N0 or m in self.cancelled:
                        continue
                    bg = self.base_assign[s].get(m)
                    if bg is None or bg == g:
                        continue
                    for n in list(self.groups[s][bg]):
                        if n == m:
                            continue
                        if s < S_MOR and (self.off_conflict(m, s, bg) or self.off_conflict(n, s, g)):
                            continue
                        nb = self.base_assign[s].get(n) if (n < N0 and n not in self.cancelled) else None
                        net = -1 + (-1 if nb == g else (1 if nb is not None else 0))
                        if net >= 0:
                            continue          # 对方是原成员且不回位 -> 净降为 0, 不换
                        self.apply_swap(s, m, n, g, bg)
                        if self.violation() > 0:
                            self.apply_swap(s, m, n, bg, g)   # 回滚
                            continue
                        improved = True
                        break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                return

    # ---- 主修复流程 ----
    def run(self):
        t = {s: self.targets(s) for s in range(S_ALL)}
        self.quota_lo, self.quota_hi = {}, {}
        for s in range(S_ALL):
            self.quota_lo[s], self.quota_hi[s], _ = self.quota_bounds(s, t[s])
        self.phase_insert(t)
        best = None
        for _ in range(60):
            moved_any = False
            for s in range(S_ALL):
                lo, hi, _ = self.quota_bounds(s, t[s])
                if self.phase_rebalance(t[s], s, lo, hi):
                    moved_any = True
                if self.phase_quota(s, lo, hi):
                    moved_any = True
            # 每轮快照, 保留(违规, 改动人次)字典序最优: 防止阶段间振荡累计改动
            v, ch = self.violation(), len(self.changes())
            if best is None or (v, ch) < best[:2]:
                best = (v, ch, self.snapshot())
            if v == 0 or not moved_any:
                break
        self.restore(best[2])
        if best[0] > 0:                     # 贪心残留 -> 微型退火兜底
            self.mini_repair()
        self.compress_changes()              # 确定性回位, 压缩改动人次
        self.verify()
        return self.changes()

    def changes(self):
        ch = []
        for s in range(S_ALL):
            for g, mem in enumerate(self.groups[s]):
                for m in mem:
                    if m < N0 and m not in self.cancelled:
                        if self.base_assign[s][m] != g:
                            ch.append((s, m, self.base_assign[s][m], g))
        return ch

    def verify(self):
        """独立复核(动态模式): 规模=平衡多集, 配额在动态盒内, 职员互异, 每人每场恰一组, P 一致"""
        for s in range(S_ALL):
            G = NGROUPS[s]
            q, r = divmod(self.M, G)
            sizes = sorted(len(gg) for gg in self.groups[s])
            assert sizes == sorted([q + 1] * r + [q] * (G - r)), \
                f"规模失衡 s={s}: {sizes}"
            IHs = sum(1 for m in self.attendees if self.is_ih[m])
            seen = set()
            for g, mem in enumerate(self.groups[s]):
                sz = len(mem)
                ideal = IHs * sz / self.M
                lo, hi = int(math.floor(ideal)), int(math.ceil(ideal))
                ihc_ = self.ihc(s, g)
                assert lo <= ihc_ <= hi, f"配额越界 s={s} g={g}"
                for m in mem:
                    assert m not in seen
                    seen.add(m)
            assert len(seen) == self.M, f"场次 {s} 人数 {len(seen)} != {self.M}"
        for m in self.attendees:
            assert None not in self.m_off[m] and len(set(self.m_off[m])) == 3, f"成员 {m+1} 上午职员重复"
        P2 = pair_matrix(self.groups, self.D)
        assert np.array_equal(P2, self.P), "增量矩阵与复核矩阵不一致"


def run_repair(groups0, cancelled, added, seed=1):
    """多次完整重试(不同贪心随机变体), 保留改动人次最小的成功解"""
    best_result = None
    for attempt in range(5):
        t0 = time.perf_counter()
        rng = random.Random(seed + attempt * 1013)
        try:
            rep = Repairer(groups0, cancelled, added, rng)
            rep.run()
        except AssertionError:
            continue
        el = (time.perf_counter() - t0) * 1000
        ch = rep.changes()
        if best_result is None or len(ch) < len(best_result[1]):
            met = metrics(rep.groups, rep.D, rep.M)
            best_result = (rep, ch, el, met)
        if len(ch) <= max(3, 2 * len(cancelled) + len(added)):
            break                        # 改动已与扰动同阶, 足够好
    if best_result is None:
        raise RuntimeError("修复失败(多次重试后仍不可行)")
    return best_result


def fmt_changes(ch):
    if not ch:
        return "无(零改动)"
    out = []
    for s, m, og, ng in ch:
        per = f"上午{s+1}" if s < S_MOR else f"下午{s+1-S_MOR}"
        out.append(f"{per}: 成员{m+1} 组{og+1}->{ng+1}")
    return "; ".join(out)


def main():
    groups0 = load_base(os.path.join(HERE, "assignments.csv"))
    base_met = metrics(groups0, N0, N0)
    lines = ["================ 第 7 节: 动态调整实验结果 ================",
             f"基解指标: 未相遇对数 gap={base_met['gap']}  最大同组={base_met['maxc']}  "
             f"surplus={base_met['surplus']}",
             "",
             "---- 情景一: 提前一小时通知取消 3 人(成员 5, 17, 23) ----"]
    rep, ch, el, met = run_repair(groups0, cancelled={4, 16, 22}, added=[])
    lines.append(f"改动人次 = {len(ch)}  涉及成员 = {sorted(set(m for _, m, _, _ in ch), key=lambda x: x)}")
    lines.append(f"涉及成员(编号) = {[m+1 for m in sorted(set(m for _, m, _, _ in ch))]}")
    lines.append(f"修复耗时 = {el:.1f} ms")
    lines.append(f"修复后: 在场 {rep.M} 人, gap={met['gap']}/{met['total']}, 最大同组={met['maxc']}, surplus={met['surplus']}")
    lines.append("明细: " + fmt_changes(ch))
    lines.append("")
    lines.append("---- 情景二: 空降 2 名外部成员(编号 30, 31) ----")
    rep2, ch2, el2, met2 = run_repair(groups0, cancelled=set(), added=[(29, False), (30, False)])
    lines.append(f"改动人次(原成员被移动) = {len(ch2)}  修复耗时 = {el2:.1f} ms")
    lines.append(f"修复后: 在场 {rep2.M} 人, gap={met2['gap']}/{met2['total']}, 最大同组={met2['maxc']}, surplus={met2['surplus']}")
    lines.append("明细: " + fmt_changes(ch2))
    lines.append("")
    lines.append("---- 批量模拟: 随机取消率 5%~30%, 每档 100 次 ----")
    hdr = f"{'取消率':>6} {'取消人数':>6} {'改动人次(均/最大)':>16} {'涉及成员(均)':>10} {'耗时ms(均/最大)':>14} {'gap(均)':>8} {'最大同组(均)':>10}"
    lines.append(hdr)
    rng = random.Random(777)
    for rate in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        k = round(rate * N0)
        stats = []
        for _ in range(100):
            canc = set(rng.sample(range(N0), k))
            r, c, e, m = run_repair(groups0, canc, [], seed=rng.randrange(10**6))
            stats.append((len(c), len(set(x for _, x, _, _ in c)), e, m['gap'], m['maxc']))
        nch = [a for a, b, c, d, e in stats]
        nmem = [b for a, b, c, d, e in stats]
        els = [c for a, b, c, d, e in stats]
        gaps = [d for a, b, c, d, e in stats]
        maxs = [e for a, b, c, d, e in stats]
        lines.append(f"{rate:>6.0%} {k:>8} {np.mean(nch):>10.1f}/{max(nch):<5d} "
                     f"{np.mean(nmem):>10.1f} {np.mean(els):>10.1f}/{max(els):<4.1f} "
                     f"{np.mean(gaps):>8.1f} {np.mean(maxs):>10.2f}")
    lines.append("")
    lines.append("注: gap = 未相遇成员对数(结构下界差距), 每次模拟各自重算目标规模与配额界。")
    out = "\n".join(lines)
    with open(os.path.join(HERE, "adjust_results.txt"), "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
