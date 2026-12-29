# -*- coding: utf-8 -*-
"""
网页化故障树分析系统 —— 独立计算内核（公开算法实现）

本模块依据公开文献独立编写，不依赖、不复制任何第三方桌面软件的源代码或反编译产物：
  [1] VESELY W E, GOLDBERG F F, ROBERTS N H, et al. Fault tree handbook:
      NUREG-0492[R]. U.S. Nuclear Regulatory Commission, 1981.
  [2] RAUZY A. New algorithms for fault trees analysis[J].
      Reliability Engineering & System Safety, 1993, 40(3): 203-211.
  [3] BRYANT R E. Graph-based algorithms for Boolean function manipulation[J].
      IEEE Transactions on Computers, 1986, C-35(8): 677-691.

实现内容：
  - 最小割集/最小径集：布尔集合自底向上展开 + 吸收律约简；
  - 顶事件概率：在割集侧与径集侧中选择集合数较少的一侧做容斥原理展开；
  - 概率重要度：对容斥多项式逐项求偏导；
  - 临界重要度：I_c(i) = q_i / P(T) * I_g(i)，P(T)=0 时返回 NaN 并显式提示；
  - 结构重要度：真值表枚举（Birnbaum 结构重要度）与定性排序链；
  - 工作精度：Python Decimal 可配置小数位上限 s，支持固定档与按树结构自动选档。

许可：Apache License 2.0（见仓库根目录 LICENSE）。
"""
from __future__ import annotations

import itertools
import math
import warnings
import decimal as _decimal
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from fta_model import ModelError, collect_basic_events, normalize_model

# ---------------------------------------------------------------------------
# 工作精度配置
# ---------------------------------------------------------------------------
DECIMAL_PRECISION = 29          # 默认有效数字位数
CS_MAX_SCALE = 28               # 中间运算保留的小数位上限（默认 28 位）
AUTO_MODE = False
AUTO_TARGET_DIGITS = 28
LAST_AUTO_SCALE: Optional[int] = None
LAST_WARNING: str = ""

MAX_EXPANDED_TERMS = 20_000     # 候选展开项上限
MAX_IE_SETS = 16                # 容斥集合数上限
MAX_TRUTH_TABLE_EVENTS = 20     # 真值表枚举底事件数硬上限
MAX_TRUTH_TABLE_ROWS = 4096     # 真值表默认输出行数上限（默认最多 12 个底事件）
MAX_AUTO_SCALE = 512            # 自动选档小数位上限


def _set_context_precision() -> None:
    _decimal.getcontext().prec = max(DECIMAL_PRECISION, CS_MAX_SCALE + 30)
    _decimal.getcontext().rounding = ROUND_HALF_EVEN


_set_context_precision()


def set_cs_max_scale(max_scale, r: int = 28) -> int:
    """设置工作精度的小数位上限 s。

    - 传入正整数 s：固定保留 s 位小数；s=28 为默认工作档；
    - 传入 "auto"：按树结构递推的最小割集概率量级上界 e 与容斥集合数 K 自动选档：
          s = max(28, ceil(e) + ceil(log10(2^K - 1)) + r)，上限 512 位。
    返回当前生效的 scale（"auto" 模式下返回上一次解析值）。
    """
    global CS_MAX_SCALE, AUTO_MODE, AUTO_TARGET_DIGITS
    if max_scale == "auto":
        if r < 1:
            raise ValueError("target accuracy r must be >= 1")
        AUTO_MODE = True
        AUTO_TARGET_DIGITS = int(r)
        return CS_MAX_SCALE
    if isinstance(max_scale, bool) or not isinstance(max_scale, int) or max_scale < 1:
        raise ValueError("max_scale must be a positive int or 'auto'")
    AUTO_MODE = False
    CS_MAX_SCALE = int(max_scale)
    _set_context_precision()
    return CS_MAX_SCALE


def _set_effective_scale(scale: int) -> None:
    global CS_MAX_SCALE, LAST_AUTO_SCALE
    CS_MAX_SCALE = int(scale)
    LAST_AUTO_SCALE = int(scale)
    _set_context_precision()


def _d(value: Any) -> Decimal:
    """从字符串/数值构造 Decimal；保留输入字符串的全部十进制位。"""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _q(x: Decimal) -> Decimal:
    """把中间运算结果按当前工作精度 quantize 到 CS_MAX_SCALE 位小数。"""
    if not x.is_finite():
        return x
    return x.quantize(Decimal(1).scaleb(-CS_MAX_SCALE), rounding=ROUND_HALF_EVEN)


def _mul(a: Decimal, b: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PRECISION, CS_MAX_SCALE + 30)
        ctx.rounding = ROUND_HALF_EVEN
        return _q(a * b)


def _add(a: Decimal, b: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PRECISION, CS_MAX_SCALE + 30)
        ctx.rounding = ROUND_HALF_EVEN
        return _q(a + b)


def _sub(a: Decimal, b: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PRECISION, CS_MAX_SCALE + 30)
        ctx.rounding = ROUND_HALF_EVEN
        return _q(a - b)


def _div(a: Decimal, b: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PRECISION, CS_MAX_SCALE + 30)
        ctx.rounding = ROUND_HALF_EVEN
        return _q(a / b)


def _dfmt(value: Any) -> str:
    """格式化 Decimal 输出；NaN 显式标注为未定义。"""
    if isinstance(value, Decimal) and value.is_nan():
        return "NaN（未定义）"
    if not isinstance(value, Decimal):
        return str(value)
    return format(value.normalize(), "f")


# ---------------------------------------------------------------------------
# 树结构与自动选档
# ---------------------------------------------------------------------------
class _Tree:
    """规范化模型的邻接表视图，并缓存底事件概率。"""

    def __init__(self, model: Dict[str, Any]):
        model = normalize_model(model)
        self.model = model
        self.top = model["top"]
        self.nodes = {n["id"]: n for n in model["nodes"]}
        self.children: Dict[str, List[str]] = {n["id"]: [] for n in model["nodes"]}
        self.parent: Dict[str, str] = {}
        for e in model["edges"]:
            self.children[e["from"]].append(e["to"])
            self.parent[e["to"]] = e["from"]
        self.basics = collect_basic_events(model)
        self.event_index: Dict[str, int] = {
            eid: i for i, eid in enumerate(self.sorted_basic_ids())
        }
        self.prob_by_id: Dict[str, Decimal] = {
            str(b["id"]).upper(): _d(b["probability"])
            for b in self.basics
            if b.get("prob_known") and b.get("probability") not in (None, "")
        }
        if AUTO_MODE:
            _set_effective_scale(_auto_scale_for_tree(self, AUTO_TARGET_DIGITS))

    def gate(self, nid: str) -> str:
        return str(self.nodes[nid].get("gate", "OR")).upper()

    def is_basic(self, nid: str) -> bool:
        return self.nodes[nid]["type"] == "basic"

    def sorted_basic_ids(self) -> List[str]:
        return sorted({str(b["id"]).upper() for b in self.basics}, key=lambda x: (len(x), x))


def _auto_scale_for_tree(tree: _Tree, r: int) -> int:
    """由树结构在 O(|节点|) 内递推 e 与 K，按公开误差界公式选档。

    e：最小割集概率量级的负对数上界（AND 门求和、OR 门取最小）；
    K = min(|最小割集|、|最小径集|)，N = 2^K - 1 为容斥项数。
    因此 s = max(28, ceil(e) + ceil(log10(2^K - 1)) + r)。
    """
    memo: Dict[str, Tuple[Optional[float], int, int]] = {}

    def dfs(nid: str) -> Tuple[Optional[float], int, int]:
        if nid in memo:
            return memo[nid]
        if tree.is_basic(nid):
            eid = str(tree.nodes[nid].get("event_id") or nid).upper()
            p = tree.prob_by_id.get(eid)
            ex = None if p is None or p <= 0 else (float(-p.log10()) if p >= Decimal("1e-300") else 300.0)
            memo[nid] = (ex, 1, 1)
            return memo[nid]
        kids = [dfs(c) for c in tree.children[nid]]
        if not kids:
            memo[nid] = (None, 1, 1)
            return memo[nid]
        is_and = tree.gate(nid) == "AND"
        exs = [k[0] for k in kids if k[0] is not None]
        ex = (sum(exs) if len(exs) == len(kids) else None) if is_and else (min(exs) if exs else None)
        cap = 10 ** 9
        nc, np_ = (1, 0) if is_and else (0, 1)
        for _, c, p in kids:
            if is_and:
                nc = min(cap, nc * c)
                np_ = min(cap, np_ + p)
            else:
                nc = min(cap, nc + c)
                np_ = min(cap, np_ * p)
        memo[nid] = (ex, nc, np_)
        return memo[nid]

    ex, nc, np_ = dfs(tree.top)
    if ex is None:
        return 28
    e = int(math.ceil(ex))
    k_sets = max(1, min(nc, np_))
    n_terms = (1 << min(k_sets, 64)) - 1
    log10_terms = int(math.ceil(math.log10(n_terms)))
    return min(MAX_AUTO_SCALE, max(28, e + log10_terms + int(r)))


# ---------------------------------------------------------------------------
# 布尔集合展开与吸收律
# ---------------------------------------------------------------------------
def _event_key(eid: str) -> Tuple[int, str]:
    digits = "".join(ch for ch in eid if ch.isdigit())
    return ((int(digits) if digits else 10 ** 9), eid)


def order_cut_set(cut: Iterable[str]) -> str:
    items = sorted({str(x).upper() for x in cut}, key=_event_key)
    return "*".join(items) if items else "1"


def _absorb(sets: Set[int]) -> Set[int]:
    """吸收律：若 A ⊂ B（位掩码 A & B == A），则删除 B。"""
    ordered = sorted(sets, key=lambda s: (s.bit_count(), s))
    kept: List[int] = []
    for cur in ordered:
        c_size = cur.bit_count()
        if not any((k & cur) == k for k in kept if k.bit_count() < c_size):
            kept.append(cur)
    return set(kept)


def _expand_sets(tree: _Tree, nid: str, dual: bool = False,
                 memo: Optional[Dict[str, Set[int]]] = None) -> Set[int]:
    """自底向上求最小割集（dual=False）或最小径集（dual=True），以位掩码表示集合。"""
    if memo is None:
        memo = {}
    if nid in memo:
        return memo[nid]
    if tree.is_basic(nid):
        eid = str(tree.nodes[nid].get("event_id") or nid).upper()
        out = {1 << tree.event_index.get(eid, 0)}
    else:
        is_and = tree.gate(nid) == "AND"
        if dual:
            is_and = not is_and
        child_sets = [_expand_sets(tree, c, dual, memo) for c in tree.children[nid]]
        if not child_sets:
            out = set()
        elif is_and:
            acc: Set[int] = {0}
            for cs in child_sets:
                if len(acc) * len(cs) > MAX_EXPANDED_TERMS:
                    raise ModelError("候选展开项超过上限，请减小模型规模或增加门分层")
                acc = {a | b for a in acc for b in cs}
                acc = _absorb(acc)
            out = acc
        else:
            raw: Set[int] = set()
            for cs in child_sets:
                raw |= cs
                if len(raw) > MAX_EXPANDED_TERMS:
                    raise ModelError("候选展开项超过上限，请减小模型规模或增加门分层")
            out = _absorb(raw)
    memo[nid] = out
    return out


def _sets_to_strings(sets: Set[int], tree: _Tree) -> List[str]:
    names = tree.sorted_basic_ids()
    def to_str(mask: int) -> str:
        return "*".join(names[i] for i in range(len(names)) if mask & (1 << i)) or "1"
    return sorted((to_str(s) for s in sets), key=lambda t: (t.count("*"), t))


def min_cut_sets(model: Dict[str, Any]) -> List[str]:
    tree = _Tree(model)
    return _sets_to_strings(_expand_sets(tree, tree.top, dual=False), tree)


def min_path_sets(model: Dict[str, Any]) -> List[str]:
    tree = _Tree(model)
    return _sets_to_strings(_expand_sets(tree, tree.top, dual=True), tree)


def all_cut_sets(model: Dict[str, Any]) -> List[str]:
    """布尔表达式展开后的全部 DNF 割集项（未吸收）。"""
    tree = _Tree(model)

    def rec(nid: str) -> Set[int]:
        if tree.is_basic(nid):
            eid = str(tree.nodes[nid].get("event_id") or nid).upper()
            return {1 << tree.event_index.get(eid, 0)}
        kids = [rec(c) for c in tree.children[nid]]
        if tree.gate(nid) == "AND":
            acc: Set[int] = {0}
            for cs in kids:
                if len(acc) * len(cs) > MAX_EXPANDED_TERMS:
                    raise ModelError("候选展开项超过上限")
                acc = {a | b for a in acc for b in cs}
            return acc
        raw: Set[int] = set()
        for cs in kids:
            raw |= cs
            if len(raw) > MAX_EXPANDED_TERMS:
                raise ModelError("候选展开项超过上限")
        return raw

    return _sets_to_strings(rec(tree.top), tree)


def _parse_cut(cut: str) -> Tuple[str, ...]:
    return tuple(x.strip().upper() for x in cut.split("*") if x.strip())


# ---------------------------------------------------------------------------
# 容斥原理定量计算与重要度
# ---------------------------------------------------------------------------
def _check_ie_limit(sets: Sequence[str]) -> None:
    if len(sets) > MAX_IE_SETS:
        raise ModelError(
            f"容斥集合数 {len(sets)} 超过上限 {MAX_IE_SETS}，请简化模型或改用 BDD 型求解器"
        )


def _inclusion_exclusion(tree: _Tree, sets: Sequence[str], complement: bool = False) -> Decimal:
    """对给定集合族求并集概率；complement=True 时以 1-q_e 作为文本概率。"""
    _check_ie_limit(sets)
    parsed = [_parse_cut(s) for s in sets]
    literal: Dict[str, Decimal] = {
        eid: (_sub(Decimal(1), q) if complement else q)
        for eid, q in tree.prob_by_id.items()
    }
    total = Decimal(0)
    for r in range(1, len(parsed) + 1):
        sign = 1 if r % 2 == 1 else -1
        for combo in itertools.combinations(parsed, r):
            union: Set[str] = set()
            for c in combo:
                union.update(c)
            term = Decimal(1)
            for eid in sorted(union, key=_event_key):
                term = _mul(term, literal.get(eid, Decimal(0)))
            total = _add(total, term) if sign > 0 else _sub(total, term)
    return total


def _choose_side(cuts: Sequence[str], paths: Sequence[str]):
    return ("cut", cuts) if len(cuts) <= len(paths) else ("path", paths)


def top_probability_by_cut_sets(model: Dict[str, Any], cuts: List[str]) -> Decimal:
    return _inclusion_exclusion(_Tree(model), cuts, complement=False)


def top_probability_by_path_sets(model: Dict[str, Any], paths: List[str]) -> Decimal:
    tree = _Tree(model)
    return _sub(Decimal(1), _inclusion_exclusion(tree, paths, complement=True))


def top_event_probability(model: Dict[str, Any]) -> Decimal:
    tree = _Tree(model)
    side, chosen = _choose_side(min_cut_sets(model), min_path_sets(model))
    if side == "cut":
        return _inclusion_exclusion(tree, chosen, complement=False)
    return _sub(Decimal(1), _inclusion_exclusion(tree, chosen, complement=True))


def _importance_from_sets(tree: _Tree, sets: Sequence[str], complement: bool) -> Dict[str, Decimal]:
    """对容斥多项式逐项求 ∂/∂q_i（割集侧与径集侧的符号均为 (-1)^(|J|+1)）。"""
    _check_ie_limit(sets)
    parsed = [_parse_cut(s) for s in sets]
    literals = {
        eid: (_sub(Decimal(1), q) if complement else q)
        for eid, q in tree.prob_by_id.items()
    }
    out: Dict[str, Decimal] = {eid: Decimal(0) for eid in tree.sorted_basic_ids()}
    for r in range(1, len(parsed) + 1):
        sign = 1 if r % 2 == 1 else -1
        for combo in itertools.combinations(parsed, r):
            union: Set[str] = set()
            for c in combo:
                union.update(c)
            for eid in union:
                deriv = Decimal(1)
                for other in sorted(union - {eid}, key=_event_key):
                    deriv = _mul(deriv, literals.get(other, Decimal(0)))
                out[eid] = _add(out[eid], deriv) if sign > 0 else _sub(out[eid], deriv)
    return out


def probability_importance(model: Dict[str, Any]) -> Dict[str, Decimal]:
    tree = _Tree(model)
    side, chosen = _choose_side(min_cut_sets(model), min_path_sets(model))
    return _importance_from_sets(tree, chosen, complement=(side == "path"))


def critical_importance(model: Dict[str, Any]) -> Dict[str, Decimal]:
    """临界重要度 I_c(i) = q_i / P(T) * I_g(i)。

    当 P(T)=0 时 I_c(i) 数学上无定义：返回 Decimal('NaN') 并写入 LAST_WARNING，
    不返回 0，以免给出与安全语义相反的结论。
    """
    global LAST_WARNING
    tree = _Tree(model)
    side, chosen = _choose_side(min_cut_sets(model), min_path_sets(model))
    top_p = (_inclusion_exclusion(tree, chosen, complement=False) if side == "cut"
             else _sub(Decimal(1), _inclusion_exclusion(tree, chosen, complement=True)))
    ig = _importance_from_sets(tree, chosen, complement=(side == "path"))
    out: Dict[str, Decimal] = {eid: Decimal(0) for eid in tree.sorted_basic_ids()}
    if top_p <= 0:
        msg = "P(T)=0，临界重要度 I_c(i)=q_i/P(T)*I_g(i) 无定义，已返回 NaN（请改用概率重要度 I_g 判断）。"
        LAST_WARNING = msg
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        for eid in out:
            out[eid] = Decimal("NaN")
        return out
    LAST_WARNING = ""
    for eid, q in tree.prob_by_id.items():
        out[eid] = _mul(_div(q, top_p), ig[eid])
    return out


# ---------------------------------------------------------------------------
# 结构重要度与真值表
# ---------------------------------------------------------------------------
def _top_value(tree: _Tree, state: Dict[str, int], nid: str) -> int:
    if tree.is_basic(nid):
        return state.get(str(tree.nodes[nid].get("event_id") or nid).upper(), 0)
    vals = [_top_value(tree, state, c) for c in tree.children[nid]]
    if not vals:
        return 0
    return int(all(vals)) if tree.gate(nid) == "AND" else int(any(vals))


def truth_table(model: Dict[str, Any], max_rows: int = MAX_TRUTH_TABLE_ROWS) -> Dict[str, Any]:
    tree = _Tree(model)
    events = tree.sorted_basic_ids()
    n = len(events)
    if n > MAX_TRUTH_TABLE_EVENTS or (1 << n) > max_rows:
        raise ModelError(f"底事件数 {n} 超过真值表枚举上限")
    rows = []
    for bits in itertools.product((0, 1), repeat=n):
        state = dict(zip(events, bits))
        rows.append(list(bits) + [_top_value(tree, state, tree.top)])
    return {"events": events, "rows": rows, "truncated": False}


class _BDD:
    """简约有序二元决策图（ROBDD），用于精确统计结构重要度。"""

    def __init__(self, nvars: int):
        self.nvars = nvars
        # 0 与 1 保留为终端节点（False / True），内部节点从 2 开始编号
        self.var: List[int] = [0, 0]
        self.low: List[int] = [0, 0]
        self.high: List[int] = [0, 0]
        self.unique: Dict[Tuple[int, int, int], int] = {}
        self.apply_cache: Dict[Tuple[str, int, int], int] = {}

    def mk(self, v: int, lo: int, hi: int) -> int:
        if lo == hi:
            return lo
        key = (v, lo, hi)
        node = self.unique.get(key)
        if node is None:
            node = len(self.var)
            self.var.append(v); self.low.append(lo); self.high.append(hi)
            self.unique[key] = node
        return node

    def apply(self, op: str, u: int, v: int) -> int:
        if op == "AND":
            if u == 0 or v == 0: return 0
            if u == 1: return v
            if v == 1: return u
            if u == v: return u
        else:
            if u == 1 or v == 1: return 1
            if u == 0: return v
            if v == 0: return u
            if u == v: return u
        key = (op, min(u, v), max(u, v))
        res = self.apply_cache.get(key)
        if res is not None:
            return res
        top = min(self.var[u], self.var[v])
        ulo, uhi = (self.low[u], self.high[u]) if self.var[u] == top else (u, u)
        vlo, vhi = (self.low[v], self.high[v]) if self.var[v] == top else (v, v)
        res = self.mk(top, self.apply(op, ulo, vlo), self.apply(op, uhi, vhi))
        self.apply_cache[key] = res
        return res

    def count_with_fixed(self, root: int, fixed: int, val: int) -> int:
        """统计满足 root 且变量 fixed 取值为 val 的完整赋值数。"""
        memo: Dict[int, int] = {}

        def cnt(u: int, level: int) -> int:
            if u <= 1:
                return (1 << (self.nvars - level)) if u == 1 else 0
            key = (u, level)
            if key in memo:
                return memo[key]
            v = self.var[u]
            skip = 1 << (v - level)
            if v == fixed:
                r = skip * cnt(self.high[u] if val else self.low[u], v + 1)
            else:
                r = skip * (cnt(self.low[u], v + 1) + cnt(self.high[u], v + 1))
            memo[key] = r
            return r

        return cnt(root, 0)


def _structure_counts_via_bdd(tree: _Tree) -> Dict[str, int]:
    events = tree.sorted_basic_ids()
    bdd = _BDD(len(events))
    idx = tree.event_index

    def build(nid: str) -> int:
        if tree.is_basic(nid):
            eid = str(tree.nodes[nid].get("event_id") or nid).upper()
            return bdd.mk(idx[eid], 0, 1)
        kids = [build(c) for c in tree.children[nid]]
        if not kids:
            return 0
        op = "AND" if tree.gate(nid) == "AND" else "OR"
        out = kids[0]
        for k in kids[1:]:
            out = bdd.apply(op, out, k)
        return out

    root = build(tree.top)
    counts = {}
    for i, eid in enumerate(events):
        c1 = bdd.count_with_fixed(root, i, 1)
        c0 = bdd.count_with_fixed(root, i, 0)
        counts[eid] = max(0, c1 - c0)   # 单调与/或树：q_i=1 的满足集合包含 q_i=0
    return counts


def numeric_structure_importance(model: Dict[str, Any]) -> Dict[str, str]:
    """Birnbaum 结构重要度：翻转单个底事件能改变顶事件状态的组合数 / 2^(n-1)（BDD 精确统计）。"""
    tree = _Tree(model)
    events = tree.sorted_basic_ids()
    n = len(events)
    if n == 0:
        return {}
    counts = _structure_counts_via_bdd(tree)
    denom = 1 << (n - 1)
    return {eid: f"{counts[eid]}/{denom} = {Decimal(counts[eid]) / Decimal(denom)}"
            for eid in events}


def structure_importance_chain(model: Dict[str, Any]) -> str:
    """按 BDD 精确结构重要度给出定性排序链。"""
    tree = _Tree(model)
    events = tree.sorted_basic_ids()
    if not events:
        return "（无底事件）"
    counts = _structure_counts_via_bdd(tree)
    groups: List[Tuple[int, List[str]]] = []
    for eid in events:
        v = counts[eid]
        if groups and groups[-1][0] == v:
            groups[-1][1].append(eid)
        else:
            groups.append((v, [eid]))
    groups.sort(key=lambda g: -g[0])
    return " > ".join(" = ".join(ids) for _, ids in groups)


def check_structure(model: Dict[str, Any]) -> str:
    """检查结构完整性：返回异常节点描述，空串表示通过。"""
    tree = _Tree(model)
    problems: List[str] = []
    reached: Set[str] = set()

    def walk(nid: str, stack: Set[str]) -> None:
        if nid in stack:
            problems.append(f"{nid}（成环）")
            return
        if nid in reached:
            return
        reached.add(nid)
        node = tree.nodes.get(nid)
        if node is None:
            problems.append(f"{nid}（缺失）")
            return
        if node["type"] != "basic":
            kids = tree.children[nid]
            if not kids:
                problems.append(f"{nid}（无子节点）")
            for c in kids:
                walk(c, stack | {nid})

    walk(tree.top, set())
    return "、".join(problems)


def check_probabilities(model: Dict[str, Any]) -> List[str]:
    """检查底事件概率是否齐全且合法。"""
    tree = _Tree(model)
    return [b["id"] for b in tree.basics
            if not b.get("prob_known") or b.get("probability") in (None, "")]
