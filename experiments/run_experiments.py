# -*- coding: utf-8 -*-
"""独立内核试验复现脚本。

生成论文中的基准算例、30 棵随机树、k=12 小概率算例、共因树与规模计时，
精确参考值均由 2^n 状态有理数枚举（fractions.Fraction）独立给出。
运行：python experiments/run_experiments.py（需 Flask 依赖以外的标准库即可）
"""
from __future__ import annotations

import itertools
import json
import os
import random
import statistics
import sys
import time
from decimal import Decimal
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "deploy", "fault-tree-html"))

import fta_algorithm as algo  # noqa: E402
from fta_model import normalize_model  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")


def make_model(gate_structure, probs, top="T"):
    """gate_structure: dict of node_id -> (gate, [child_ids]); basic nodes are leaves."""
    nodes, edges = [], []
    for nid, (gate, kids) in gate_structure.items():
        nodes.append({"id": nid, "type": "top" if nid == top else "middle",
                      "gate": gate, "x": 0, "y": 0})
        for c in kids:
            edges.append({"from": nid, "to": c})
    referenced = {e["to"] for e in edges}
    gate_ids = set(gate_structure)
    for bid in sorted(referenced - gate_ids, key=lambda x: (len(x), x)):
        idx = int(bid[1:]) - 1
        nodes.append({"id": bid, "type": "basic", "event_id": bid,
                      "probability": str(probs[idx]) if probs is not None else None,
                      "x": 0, "y": 1})
    return normalize_model({"top": top, "nodes": nodes, "edges": edges})


def exact_enumeration(model):
    """2^n 状态有理数枚举，返回精确 P(T)、I_g、I_c、结构重要度。"""
    tree = algo._Tree(model)
    events = tree.sorted_basic_ids()
    n = len(events)
    q = {e: Fraction(str(tree.prob_by_id[e])) if e in tree.prob_by_id else Fraction(0)
         for e in events}
    pt = Fraction(0)
    ig = {e: Fraction(0) for e in events}
    struct = {e: 0 for e in events}
    for bits in itertools.product((0, 1), repeat=n):
        state = dict(zip(events, bits))
        w = Fraction(1)
        for e in events:
            w *= q[e] if state[e] else (1 - q[e])
        if algo._top_value(tree, state, tree.top):
            pt += w
    # P(T) 对 q_e 的偏导 = Σ_{其他变量赋值} [T(q_e=1) - T(q_e=0)]·Π_{j≠e} p_j
    for e in events:
        others = [j for j in events if j != e]
        for bits in itertools.product((0, 1), repeat=n - 1):
            os = dict(zip(others, bits))
            s0 = dict(os, **{e: 0})
            s1 = dict(os, **{e: 1})
            if algo._top_value(tree, s1, tree.top) != algo._top_value(tree, s0, tree.top):
                struct[e] += 1
                dw = Fraction(1)
                for j in others:
                    dw *= q[j] if os[j] else (1 - q[j])
                ig[e] += dw
    ic = {e: (q[e] / pt * ig[e] if pt > 0 else None) for e in events}
    denom = 1 << (n - 1)
    return {"P_T": pt, "Ig": ig, "Ic": ic,
            "Iphi": {e: Fraction(struct[e], denom) for e in events}}


def frac_to_dec_str(f: Fraction, digits: int = 40) -> str:
    return str(Decimal(f.numerator) / Decimal(f.denominator)) if f.denominator else "0"


def rel_error(dec_val: Decimal, exact: Fraction) -> float:
    if exact == 0:
        return 0.0 if dec_val == 0 else float("inf")
    return abs(float((Decimal(exact.numerator) / Decimal(exact.denominator) - dec_val)
                     / (Decimal(exact.numerator) / Decimal(exact.denominator))))


def benchmark_case():
    probs = {"X1": "0.10", "X2": "0.20", "X3": "0.30", "X4": "0.40"}
    model = make_model({"T": ("OR", ["M1", "M2"]), "M1": ("AND", ["X1", "X2"]),
                        "M2": ("AND", ["X3", "X4"])}, list(probs.values()))
    # 重新以精确字符串写回概率（避免索引顺序假设）
    for n in model["nodes"]:
        if n["type"] == "basic":
            n["probability"] = probs[n["event_id"]]
    return model


def k12_model(q: str):
    structure = {"T": ("AND", [f"M{i}" for i in range(1, 13)])}
    for i in range(1, 13):
        structure[f"M{i}"] = ("OR", [f"X{2*i-1}", f"X{2*i}"])
    probs = [q] * 24
    return make_model(structure, probs)


def random_tree_model(n, probs, seed):
    """以相邻等概率合并生成静态与/或门树（门类型由 seed 决定，可复现）。"""
    rng = random.Random(seed)
    nodes = [{"id": f"X{i+1}", "type": "basic", "event_id": f"X{i+1}",
              "probability": str(probs[i]), "x": i * 100, "y": 400} for i in range(n)]
    cur = [f"X{i+1}" for i in range(n)]
    edges = []
    gid = 0
    while len(cur) > 1:
        k = len(cur) - 1
        pos = rng.randrange(k)
        gate = rng.choice(["AND", "OR"])
        nid = "T" if k == 1 else f"M{gid}"
        gid += 1
        nodes.append({"id": nid, "type": "top" if k == 1 else "middle",
                      "gate": gate, "x": 0, "y": 0})
        a, b = cur[pos], cur[pos + 1]
        edges.extend([{"from": nid, "to": a}, {"from": nid, "to": b}])
        cur = cur[:pos] + [nid] + cur[pos + 2:]
    return normalize_model({"top": "T", "nodes": nodes, "edges": edges})


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    results = {}

    # 1. 基准算例（独立有理数参考 + 独立内核工作精度档）
    bm = benchmark_case()
    ex = exact_enumeration(bm)
    bm_out = {"description": "T=X1*X2+X3*X4; q=(0.10,0.20,0.30,0.40)",
              "min_cut_sets": algo.min_cut_sets(bm),
              "min_path_sets": algo.min_path_sets(bm),
              "exact": {"P_T": str(ex["P_T"]), "Ig": {k: str(v) for k, v in ex["Ig"].items()},
                        "Ic": {k: (str(v) if v is not None else "NaN") for k, v in ex["Ic"].items()},
                        "Iphi": {k: str(v) for k, v in ex["Iphi"].items()}}}
    for scale in (28, 64, 96):
        algo.set_cs_max_scale(scale)
        bm_out[f"scale_{scale}"] = {
            "P_T": algo._dfmt(algo.top_event_probability(bm)),
            "Ig": {k: algo._dfmt(v) for k, v in algo.probability_importance(bm).items()},
            "Ic": {k: algo._dfmt(v) for k, v in algo.critical_importance(bm).items()},
            "Iphi": algo.numeric_structure_importance(bm),
        }
    results["benchmark"] = bm_out

    # 2. 输入精度与 P(T)=0 行为验证
    long_p = "0.1234567890123456789012345678"
    m_long = make_model({"T": ("AND", ["X1"])}, [long_p])
    preserved = m_long["nodes"][0]["probability"]
    zero_model = make_model({"T": ("AND", ["X1", "X2"])}, ["0", "0"])
    algo.set_cs_max_scale(28)
    ic_zero = algo.critical_importance(zero_model)
    results["code_fixes"] = {
        "long_decimal_input": long_p,
        "normalized_value": preserved,
        "exact_preserved": preserved == long_p,
        "P_T_zero_critical_importance": {k: algo._dfmt(v) for k, v in ic_zero.items()},
        "warning": algo.LAST_WARNING,
    }

    print("[stage] benchmark + code fixes done", flush=True)

    # 3. 30 棵随机树（沿用原数据中的 n 与 probs 输入，门结构由固定种子生成）
    old = json.load(open(os.path.join(DATA_DIR, "experiment_results.json"), encoding="utf-8"))
    random_out = []
    for t in old["random_trees"]:
        n, probs = t["n"], t["probs"]
        m = random_tree_model(n, probs, 20261125 + t["tree"])
        ex_t = exact_enumeration(m)
        rec = {"tree": t["tree"], "n": n, "probs": probs,
               "exact_P_T": str(ex_t["P_T"]),
               "exact_P_T_dec": frac_to_dec_str(ex_t["P_T"], 40)}
        for scale in (28, 64, "auto"):
            algo.set_cs_max_scale("auto", r=28) if scale == "auto" else algo.set_cs_max_scale(scale)
            val = algo.top_event_probability(m)
            ae = abs(Decimal(ex_t["P_T"].numerator) / Decimal(ex_t["P_T"].denominator) - val)
            rec[f"scale_{scale}"] = {
                "scale_used": algo.CS_MAX_SCALE,
                "P_T": algo._dfmt(val),
                "abs_diff": algo._dfmt(ae),
                "abs_diff_float": float(ae),
                "bit_identical": ae == 0,
                "rel_error": rel_error(val, ex_t["P_T"]),
            }
        random_out.append(rec)
    results["random_trees"] = random_out

    print("[stage] 30 random trees done", flush=True)

    # 4. k=12 小概率算例
    hp_out = []
    for q in ("0.01", "0.001", "0.0001"):
        m = k12_model(q)
        exact_pt = (Decimal(2) * Decimal(q) - Decimal(q) ** 2) ** 12
        rec = {"q": q, "exact_analytic": str(exact_pt)}
        for scale in (28, 64, 96, "auto"):
            algo.set_cs_max_scale("auto", r=28) if scale == "auto" else algo.set_cs_max_scale(scale)
            t0 = time.perf_counter()
            val = algo.top_event_probability(m)
            dt = time.perf_counter() - t0
            rel = float(abs((val - exact_pt) / exact_pt))
            rec[f"scale_{scale}"] = {
                "scale_used": algo.CS_MAX_SCALE,
                "P_T": algo._dfmt(val),
                "rel_error": rel,
                "seconds": round(dt, 3),
            }
        hp_out.append(rec)
    results["small_probability"] = hp_out

    print("[stage] k=12 small probability done", flush=True)

    # 5. 规模与耗时（k=8~12，每档 5 次中位数）
    timing = []
    for k in range(8, 13):
        print("[timing] k=", k, flush=True)
        m = k12_model("0.01") if k == 12 else make_model(
            dict({"T": ("AND", [f"M{i}" for i in range(1, k + 1)])},
                 **{f"M{i}": ("OR", [f"X{2*i-1}", f"X{2*i}"]) for i in range(1, k + 1)}),
            ["0.01"] * (2 * k))
        algo.set_cs_max_scale(28)
        cuts = algo.min_cut_sets(m)
        paths = algo.min_path_sets(m)
        t_cut, t_path, t_ie, t_end = [], [], [], []
        for _ in range(5):
            t0 = time.perf_counter(); c = algo.min_cut_sets(m); t1 = time.perf_counter()
            p = algo.min_path_sets(m); t2 = time.perf_counter()
            pv = algo._inclusion_exclusion(algo._Tree(m), c if len(c) <= len(p) else p,
                                           complement=len(c) > len(p)); t3 = time.perf_counter()
            t_cut.append(t1 - t0); t_path.append(t2 - t1); t_ie.append(t3 - t2)
            t_end.append((t3 - t0) * 1000)
        t0 = time.perf_counter(); algo.numeric_structure_importance(m); t_struct = (time.perf_counter() - t0) * 1000
        timing.append({"k": k, "cuts": len(cuts), "paths": len(paths),
                       "ie_terms": (1 << min(len(cuts), len(paths))) - 1,
                       "cut_gen_ms": round(statistics.median(t_cut) * 1000, 3),
                       "path_gen_ms": round(statistics.median(t_path) * 1000, 3),
                       "ie_sum_ms": round(statistics.median(t_ie) * 1000, 3),
                       "end_to_end_ms": round(statistics.median(t_end), 3),
                       "structure_importance_ms": round(t_struct, 3)})
    results["timing"] = timing

    out_path = os.path.join(DATA_DIR, "independent_kernel_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("WROTE", out_path)

    # 摘要打印
    bm28 = results["benchmark"]["scale_28"]
    print("benchmark P(T) s=28:", bm28["P_T"], "exact:", ex["P_T"])
    print("code fixes:", results["code_fixes"])
    print("random trees bit-identical:",
          "s=28", sum(1 for r in random_out if r["scale_28"]["bit_identical"]),
          "s=64", sum(1 for r in random_out if r["scale_64"]["bit_identical"]),
          "auto", sum(1 for r in random_out if r["scale_auto"]["bit_identical"]))
    for r in hp_out:
        print("k=12 q=", r["q"], "s=28", r["scale_28"]["P_T"], "rel", r["scale_28"]["rel_error"],
              "auto s=", r["scale_auto"]["scale_used"], "rel", r["scale_auto"]["rel_error"])
    print("timing:", [(r["k"], r["end_to_end_ms"]) for r in timing])


if __name__ == "__main__":
    main()
