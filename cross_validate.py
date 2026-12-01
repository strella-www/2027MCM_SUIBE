# -*- coding: utf-8 -*-
"""
交叉验证: 用两套独立口径复核 assignments.csv
  口径1(czx 原模型): 组规模按位置固定, 内部人严格配额 4人组=1/5人组=1-2/7-8人组=2-3
  口径2(我方模型):   组规模只看多重集, 内部人软口径 round(9*size/29) 偏差<=1
两套口径必须同时通过, 才认定基解可用。
输出: cross_validate.txt
"""
import csv, os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
N, IH = 29, 9


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    a = {s: {} for s in range(7)}
    for r in rows:
        s, g = int(r["场次"]) - 1, int(r["组"]) - 1
        for i in [int(x) for x in r["成员"].split(",")]:
            assert i not in a[s], f"重复分配 s={s} i={i}"
            a[s][i] = g
    return a


def check(a):
    errs = []
    for s in range(7):
        c = Counter(a[s].values())
        want = sorted([5, 5, 5, 5, 5, 4] if s < 3 else [8, 7, 7, 7])
        if sorted(c.values()) != want:
            errs.append(f"场{s+1} 规模多重集 {sorted(c.values())} != {want}")
        if len(a[s]) != N:
            errs.append(f"场{s+1} 人数 {len(a[s])} != 29")
        for g in c:
            mem = [i for i, v in a[s].items() if v == g]
            k = len([i for i in mem if i <= IH])
            sz = len(mem)
            # 口径1: 严格配额
            lo1, hi1 = (1, 1) if sz <= 4 else ((1, 2) if sz <= 5 else (2, 3))
            if not lo1 <= k <= hi1:
                errs.append(f"场{s+1}组{g+1} 口径1配额 {k}∉[{lo1},{hi1}]")
            # 口径2: 软口径
            t2 = round(9 * sz / 29)
            if abs(k - t2) > 1:
                errs.append(f"场{s+1}组{g+1} 口径2配额 {k}偏离{t2}>1")
    for i in range(1, 30):
        if len({a[s][i] for s in range(3)}) != 3:
            errs.append(f"成员{i} 上午职员重复")
    return errs


def cooc(a):
    c = Counter()
    for s in range(7):
        b = defaultdict(list)
        for i, g in a[s].items():
            b[g].append(i)
        for mem in b.values():
            for x in range(len(mem)):
                for y in range(x + 1, len(mem)):
                    c[tuple(sorted((mem[x], mem[y])))] += 1
    return c


def main():
    a = load(os.path.join(HERE, "assignments.csv"))
    errs = check(a)
    c = cooc(a)
    surplus = sum(v - 1 for v in c.values() if v > 1)
    hist = Counter(c.values())
    lines = [
        "================ 交叉验证结果 ================",
        "基解: czx 版 assignments.csv",
        "口径1: 组规模按位置固定 + 内部人严格配额",
        "口径2: 组规模多重集 + 内部人 round(9*size/29) 偏差<=1",
        "",
        f"双口径校验: {'全部通过' if not errs else '存在 ' + str(len(errs)) + ' 项问题'}",
    ]
    for e in errs:
        lines.append("  - " + e)
    lines += [
        "",
        f"重复同组总量 surplus : {surplus} (理论下界 126, 差距 {surplus-126})",
        f"最大同组次数         : {max(c.values())}",
        f"相遇过的成员对       : {len(c)} / 406",
        f"分布                 : " + "  ".join(f"相遇{v}次={hist[v]}对" for v in sorted(hist)),
    ]
    out = "\n".join(lines)
    with open(os.path.join(HERE, "cross_validate.txt"), "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print(out)
    assert not errs, "交叉验证未通过"


if __name__ == "__main__":
    main()
