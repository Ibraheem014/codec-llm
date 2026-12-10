#!/usr/bin/env python
"""Static __syncthreads() divergence checker for cvllm CUDA kernels.

Parses engine/src/kernels.cu (and optional headers) for all target __global__
kernels (default: bp31_* and *q8* kernels) plus any __device__ helpers that
transitively call __syncthreads() (e.g., blockReduceSum).

Checks the control-flow AST of every target kernel and helper:
  1. No __syncthreads() (direct or via helper) inside a thread-dependent,
     warp-dependent, or data-dependent conditional (if/else/switch).
     `if constexpr (...)` and provably CTA-uniform conditionals (depending only
     on kernel arguments, blockIdx.*, gridDim.*, blockDim.*, constants) are
     tracked accurately.
  2. No non-uniform early return / break / continue / goto before a reachable
     __syncthreads() in the same function or inside an enclosing loop.
  3. All for / while / do-while loops enclosing __syncthreads() must have
     loop init, condition, and step expressions depending solely on CTA-uniform
     values (never threadIdx, lane, warp, __shfl*, __ballot*, or thread-indexed
     data).

Usage:
  python tools/check_syncthreads.py
  python tools/check_syncthreads.py --file engine/src/kernels.cu --require-bp31
  python tools/check_syncthreads.py --all-kernels
  python tools/check_syncthreads.py --self-test
"""
import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


# ----------------------------------------------------------------- Tokenizer
@dataclass
class Token:
    kind: str   # ID, NUM, STR, OP, PUNCT
    val: str
    line: int


MULTI_OPS = (
    "<<<", ">>>", "<<=", ">>=", "->*", "...",
    "::", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=",
    "&&", "||", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
)


def tokenize_cuda(src: str) -> List[Token]:
    tokens: List[Token] = []
    n = len(src)
    i = 0
    line = 1
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c in " \t\r\v\f":
            i += 1
            continue
        # Line comment
        if src.startswith("//", i):
            nl = src.find("\n", i)
            if nl == -1:
                break
            i = nl
            continue
        # Block comment
        if src.startswith("/*", i):
            end = src.find("*/", i + 2)
            if end == -1:
                line += src[i:].count("\n")
                break
            line += src[i:end + 2].count("\n")
            i = end + 2
            continue
        # Preprocessor directive (line-continued)
        if c == "#":
            j = i
            while j < n:
                nl = src.find("\n", j)
                if nl == -1:
                    j = n
                    break
                if nl > 0 and src[nl - 1] == "\\":
                    line += 1
                    j = nl + 1
                    continue
                j = nl
                break
            i = j
            continue
        # String / char literal
        if c in ('"', "'"):
            q = c
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    if j + 1 < n and src[j + 1] == "\n":
                        line += 1
                    j += 2
                    continue
                if src[j] == "\n":
                    line += 1
                if src[j] == q:
                    j += 1
                    break
                j += 1
            tokens.append(Token("STR", src[i:j], line))
            i = j
            continue
        # Identifier
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(Token("ID", src[i:j], line))
            i = j
            continue
        # Number
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in "._"):
                if src[j] in "eEpP" and j + 1 < n and src[j + 1] in "+-":
                    j += 2
                else:
                    j += 1
            tokens.append(Token("NUM", src[i:j], line))
            i = j
            continue
        # Multi-char operators
        matched = None
        for op in MULTI_OPS:
            if src.startswith(op, i):
                matched = op
                break
        if matched:
            tokens.append(Token("OP", matched, line))
            i += len(matched)
            continue
        # Single-char punct / op
        if c in "(){}[];,:?":
            tokens.append(Token("PUNCT", c, line))
        else:
            tokens.append(Token("OP", c, line))
        i += 1
    return tokens


# ------------------------------------------------------- Function Extraction
@dataclass
class FuncDef:
    name: str
    qualifiers: Set[str]
    params: List[str]
    param_tokens: List[Token]
    body_tokens: List[Token]
    start_line: int
    end_line: int


QUALIFIERS = {"__global__", "__device__", "__host__", "__forceinline__", "__noinline__", "inline", "static"}


def find_matching_brace(tokens: List[Token], open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(tokens)):
        if tokens[i].val == "{":
            depth += 1
        elif tokens[i].val == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(tokens) - 1


def find_matching_paren(tokens: List[Token], open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(tokens)):
        if tokens[i].val == "(":
            depth += 1
        elif tokens[i].val == ")":
            depth -= 1
            if depth == 0:
                return i
    return len(tokens) - 1


def extract_param_names(ptoks: List[Token]) -> List[str]:
    if not ptoks:
        return []
    names = []
    cur: List[Token] = []
    depth = 0
    for tk in ptoks:
        if tk.val in "([<":
            depth += 1
        elif tk.val in ")]>":
            depth = max(0, depth - 1)
        if tk.val == "," and depth == 0:
            ids = [t.val for t in cur if t.kind == "ID"]
            if ids:
                names.append(ids[-1])
            cur = []
        else:
            # Stop collecting name before '=' default value
            if tk.val == "=" and depth == 0:
                ids = [t.val for t in cur if t.kind == "ID"]
                if ids:
                    names.append(ids[-1])
                cur = []
                # skip until comma
                while cur:
                    pass
                depth = -999
                continue
            if depth >= 0:
                cur.append(tk)
    if cur:
        ids = [t.val for t in cur if t.kind == "ID"]
        if ids:
            names.append(ids[-1])
    return names


def extract_functions(tokens: List[Token]) -> List[FuncDef]:
    funcs: List[FuncDef] = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i].val in ("__global__", "__device__"):
            quals: Set[str] = set()
            start_line = tokens[i].line
            j = i
            # scan backwards slightly in case 'template<...>' or qualifiers preceded
            # scan forward to parameter '(' and body '{'
            # Skip template<...> if present
            open_paren = -1
            body_open = -1
            k = i
            angle = 0
            while k < n:
                v = tokens[k].val
                if v in QUALIFIERS:
                    quals.add(v)
                if v == "<" and angle >= 0:
                    angle += 1
                elif v == ">" and angle > 0:
                    angle -= 1
                elif v == "(" and angle == 0:
                    # Ensure this '(' is the parameter list, not __launch_bounds__(...)
                    if k > 0 and tokens[k - 1].val == "__launch_bounds__":
                        k = find_matching_paren(tokens, k) + 1
                        continue
                    open_paren = k
                    close_paren = find_matching_paren(tokens, open_paren)
                    # Function name is token right before '('
                    fname = tokens[open_paren - 1].val if open_paren > 0 else "<anon>"
                    # Find '{' or ';' after close_paren
                    m = close_paren + 1
                    while m < n and tokens[m].val not in ("{", ";"):
                        m += 1
                    if m < n and tokens[m].val == "{":
                        body_open = m
                        body_close = find_matching_brace(tokens, body_open)
                        ptoks = tokens[open_paren + 1:close_paren]
                        funcs.append(FuncDef(
                            name=fname,
                            qualifiers=quals,
                            params=extract_param_names(ptoks),
                            param_tokens=ptoks,
                            body_tokens=tokens[body_open + 1:body_close],
                            start_line=start_line,
                            end_line=tokens[body_close].line,
                        ))
                        i = body_close + 1
                        break
                    else:
                        # Prototype declaration
                        i = m + 1
                        break
                elif v in ("{", ";") and angle == 0:
                    i = k + 1
                    break
                k += 1
            else:
                i += 1
        else:
            i += 1
    return funcs


# --------------------------------------------------------------- Statement AST
@dataclass
class Stmt:
    line: int


@dataclass
class BlockStmt(Stmt):
    stmts: List[Stmt] = field(default_factory=list)


@dataclass
class IfStmt(Stmt):
    is_constexpr: bool
    cond_tokens: List[Token]
    then_stmt: Stmt
    else_stmt: Optional[Stmt] = None


@dataclass
class LoopStmt(Stmt):
    kind: str  # "for", "while", "do"
    header_tokens: List[Token]
    body: Stmt


@dataclass
class SwitchStmt(Stmt):
    cond_tokens: List[Token]
    body: Stmt


@dataclass
class JumpStmt(Stmt):
    kind: str  # "return", "break", "continue", "goto"
    tokens: List[Token]


@dataclass
class ExprStmt(Stmt):
    tokens: List[Token]


class Parser:
    def __init__(self, tokens: List[Token]):
        self.toks = tokens
        self.pos = 0
        self.n = len(tokens)

    def peek(self, off: int = 0) -> Optional[Token]:
        idx = self.pos + off
        return self.toks[idx] if 0 <= idx < self.n else None

    def eat(self, expected: Optional[str] = None) -> Optional[Token]:
        tk = self.peek()
        if tk is None:
            return None
        if expected is not None and tk.val != expected:
            return None
        self.pos += 1
        return tk

    def parse_paren_expr(self) -> List[Token]:
        if not self.eat("("):
            return []
        out: List[Token] = []
        depth = 1
        while self.pos < self.n and depth > 0:
            tk = self.toks[self.pos]
            self.pos += 1
            if tk.val == "(":
                depth += 1
                out.append(tk)
            elif tk.val == ")":
                depth -= 1
                if depth > 0:
                    out.append(tk)
            else:
                out.append(tk)
        return out

    def parse_block(self) -> BlockStmt:
        start = self.eat("{")
        line = start.line if start else (self.peek().line if self.peek() else 0)
        stmts: List[Stmt] = []
        while self.pos < self.n:
            tk = self.peek()
            if tk.val == "}":
                self.pos += 1
                break
            stmts.append(self.parse_stmt())
        return BlockStmt(line=line, stmts=stmts)

    def parse_stmt(self) -> Stmt:
        tk = self.peek()
        if tk is None:
            return ExprStmt(line=0, tokens=[])
        v = tk.val
        if v == "{":
            return self.parse_block()
        if v == ";":
            self.pos += 1
            return ExprStmt(line=tk.line, tokens=[])
        if v == "if":
            self.pos += 1
            is_ce = False
            if self.peek() and self.peek().val == "constexpr":
                is_ce = True
                self.pos += 1
            cond = self.parse_paren_expr()
            then_s = self.parse_stmt()
            else_s = None
            if self.peek() and self.peek().val == "else":
                self.pos += 1
                else_s = self.parse_stmt()
            return IfStmt(line=tk.line, is_constexpr=is_ce, cond_tokens=cond,
                          then_stmt=then_s, else_stmt=else_s)
        if v == "for":
            self.pos += 1
            hdr = self.parse_paren_expr()
            body = self.parse_stmt()
            return LoopStmt(line=tk.line, kind="for", header_tokens=hdr, body=body)
        if v == "while":
            self.pos += 1
            hdr = self.parse_paren_expr()
            body = self.parse_stmt()
            return LoopStmt(line=tk.line, kind="while", header_tokens=hdr, body=body)
        if v == "do":
            self.pos += 1
            body = self.parse_stmt()
            if self.peek() and self.peek().val == "while":
                self.pos += 1
            hdr = self.parse_paren_expr()
            self.eat(";")
            return LoopStmt(line=tk.line, kind="do", header_tokens=hdr, body=body)
        if v == "switch":
            self.pos += 1
            cond = self.parse_paren_expr()
            body = self.parse_stmt()
            return SwitchStmt(line=tk.line, cond_tokens=cond, body=body)
        if v in ("return", "break", "continue", "goto"):
            self.pos += 1
            expr: List[Token] = []
            depth = 0
            while self.pos < self.n:
                t2 = self.toks[self.pos]
                self.pos += 1
                if t2.val in "([":
                    depth += 1
                elif t2.val in ")]":
                    depth = max(0, depth - 1)
                if t2.val == ";" and depth == 0:
                    break
                expr.append(t2)
            return JumpStmt(line=tk.line, kind=v, tokens=expr)
        # Skip case/default labels cleanly so statements inside switch parse
        if v in ("case", "default"):
            while self.pos < self.n and self.toks[self.pos].val != ":":
                self.pos += 1
            self.eat(":")
            return self.parse_stmt()
        # General expression / declaration statement until ';'
        expr = []
        pdepth = 0
        bdepth = 0
        while self.pos < self.n:
            t2 = self.toks[self.pos]
            self.pos += 1
            if t2.val == "(":
                pdepth += 1
            elif t2.val == ")":
                pdepth = max(0, pdepth - 1)
            elif t2.val == "{":
                bdepth += 1
            elif t2.val == "}":
                if bdepth == 0:
                    # Stray '}' ends enclosing block
                    self.pos -= 1
                    break
                bdepth -= 1
            if t2.val == ";" and pdepth == 0 and bdepth == 0:
                break
            expr.append(t2)
        return ExprStmt(line=tk.line, tokens=expr)


# --------------------------------------------------------- Divergence Checker
THREAD_SOURCES = {
    "threadIdx", "__shfl_sync", "__shfl_down_sync", "__shfl_up_sync",
    "__shfl_xor_sync", "__shfl", "__shfl_down", "__ballot_sync", "__ballot",
    "__any_sync", "__all_sync", "__activemask", "laneid",
}
ATOMIC_FUNCS = {
    "atomicAdd", "atomicSub", "atomicExch", "atomicMin", "atomicMax",
    "atomicInc", "atomicDec", "atomicCAS", "atomicAnd", "atomicOr", "atomicXor",
}
UNIFORM_BUILTINS = {
    "blockIdx", "gridDim", "blockDim", "warpSize",
    "min", "max", "umin", "umax", "llmin", "llmax", "fminf", "fmaxf",
    "rsqrtf", "sqrtf", "fabsf", "expf", "__expf", "logf", "ceilf", "floorf",
    "__half2float", "__float2half", "__low2float", "__high2float",
    "__ushort_as_bfloat16", "__bfloat162float",
    "true", "false", "nullptr", "NULL",
}
TYPE_KW = {
    "const", "constexpr", "volatile", "unsigned", "signed", "short", "long",
    "int", "float", "double", "char", "bool", "void", "size_t", "int8_t",
    "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t",
    "uint64_t", "__half", "__half2", "float2", "float4", "uint2", "uint4",
    "dim3", "auto", "__restrict__", "static", "register",
}


def find_calls(tokens: List[Token]) -> List[Tuple[str, int]]:
    calls = []
    for idx, tk in enumerate(tokens):
        if tk.kind == "ID" and idx + 1 < len(tokens) and tokens[idx + 1].val == "(":
            calls.append((tk.val, tk.line))
    return calls


def stmt_calls(stmt: Stmt) -> Set[str]:
    out: Set[str] = set()
    if isinstance(stmt, BlockStmt):
        for s in stmt.stmts:
            out |= stmt_calls(s)
    elif isinstance(stmt, IfStmt):
        out |= {c for c, _ in find_calls(stmt.cond_tokens)}
        out |= stmt_calls(stmt.then_stmt)
        if stmt.else_stmt:
            out |= stmt_calls(stmt.else_stmt)
    elif isinstance(stmt, LoopStmt):
        out |= {c for c, _ in find_calls(stmt.header_tokens)}
        out |= stmt_calls(stmt.body)
    elif isinstance(stmt, SwitchStmt):
        out |= {c for c, _ in find_calls(stmt.cond_tokens)}
        out |= stmt_calls(stmt.body)
    elif isinstance(stmt, JumpStmt):
        out |= {c for c, _ in find_calls(stmt.tokens)}
    elif isinstance(stmt, ExprStmt):
        out |= {c for c, _ in find_calls(stmt.tokens)}
    return out


@dataclass
class Finding:
    severity: str   # "ERROR" or "INFO"
    kernel: str
    line: int
    message: str


def expr_taint(tokens: List[Token], var_taint: Dict[str, str],
               uniform_vars: Set[str]) -> Tuple[str, List[str]]:
    """Classify an expression's uniformity across a CTA.
    Returns (taint, reasons) where taint is one of:
      'UNIFORM'      - provably identical for every thread in CTA
      'THREAD'       - depends on threadIdx / warp / lane / shuffle / ballot
      'DATA'         - depends on memory load / atomic / unknown dynamic state
    """
    reasons: List[str] = []
    taint = "UNIFORM"

    def elevate(new_t: str, why: str):
        nonlocal taint
        if new_t == "THREAD":
            taint = "THREAD"
            reasons.append(why)
        elif new_t == "DATA" and taint == "UNIFORM":
            taint = "DATA"
            reasons.append(why)

    i = 0
    n = len(tokens)
    while i < n:
        tk = tokens[i]
        if tk.kind == "ID":
            v = tk.val
            if v in THREAD_SOURCES:
                elevate("THREAD", f"uses `{v}`")
            elif v in ATOMIC_FUNCS:
                elevate("THREAD", f"uses atomic `{v}`")
            elif v in var_taint:
                vt = var_taint[v]
                if vt != "UNIFORM":
                    elevate(vt, f"var `{v}` is {vt}")
            elif v not in UNIFORM_BUILTINS and v not in TYPE_KW:
                # Check if member access like blockIdx.x or threadIdx.x (handled via base)
                prev = tokens[i - 1].val if i > 0 else ""
                nxt = tokens[i + 1].val if i + 1 < n else ""
                if prev in (".", "->"):
                    pass
                elif nxt == "(":
                    # function call on uniform args? wait to inspect args, unless unknown
                    pass
                elif v not in uniform_vars:
                    # Unknown identifier (global/shared array or external)
                    if nxt == "[":
                        elevate("DATA", f"memory subscript `{v}[...]`")
            # Pointer dereference: *ptr
            if v in uniform_vars and i > 0 and tokens[i - 1].val == "*":
                # Wait: could be multiplication a * b! Only unary deref if prev-prev is op/punct
                pp = tokens[i - 2].val if i >= 2 else "("
                if pp in ("(", "=", ",", ";", "!", "+", "-", "*", "/", "&", "|", "<", ">", "?", ":"):
                    elevate("DATA", f"pointer dereference `*{v}`")
        elif tk.val == "[":
            # Any subscript into an array/pointer might read data-dependent value
            if i > 0 and tokens[i - 1].kind == "ID":
                arr = tokens[i - 1].val
                # Look inside [...] up to matching ']'
                j = i + 1
                depth = 1
                inner: List[Token] = []
                while j < n and depth > 0:
                    if tokens[j].val == "[":
                        depth += 1
                    elif tokens[j].val == "]":
                        depth -= 1
                        if depth == 0:
                            break
                    inner.append(tokens[j])
                    j += 1
                it, ir = expr_taint(inner, var_taint, uniform_vars)
                if it == "THREAD":
                    elevate("THREAD", f"thread-indexed read `{arr}[...]`")
                else:
                    elevate("DATA", f"memory read `{arr}[...]`")
        i += 1
    return taint, list(dict.fromkeys(reasons))


def update_var_taints(tokens: List[Token], var_taint: Dict[str, str],
                      uniform_vars: Set[str], branch_taint: str):
    """Best-effort local variable declaration/assignment taint tracking."""
    if not tokens:
        return
    # Split by top-level ',' in declarations or look for '=' / '++' / '--'
    # Simple scan for `lhs = rhs` or `type lhs = rhs` or `lhs += rhs`
    depth = 0
    for idx, tk in enumerate(tokens):
        if tk.val in "([":
            depth += 1
        elif tk.val in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and tk.val in ("=", "+=", "-=", "*=", "/=", "|=", "&=", "^=", "<<=", ">>="):
            # Find LHS variable name just before '='
            lhs_idx = idx - 1
            # skip pointer/array? If lhs has '[...]' before '=', taint applies to array, not scalar
            if lhs_idx >= 0 and tokens[lhs_idx].val == "]":
                continue
            if lhs_idx >= 0 and tokens[lhs_idx].kind == "ID":
                lhs = tokens[lhs_idx].val
                # Find RHS up to next top-level ',' or end
                rhs: List[Token] = []
                d2 = 0
                for j in range(idx + 1, len(tokens)):
                    if tokens[j].val in "([":
                        d2 += 1
                    elif tokens[j].val in ")]":
                        d2 = max(0, d2 - 1)
                    elif d2 == 0 and tokens[j].val == ",":
                        break
                    rhs.append(tokens[j])
                rt, _ = expr_taint(rhs, var_taint, uniform_vars)
                if branch_taint == "THREAD" or rt == "THREAD":
                    var_taint[lhs] = "THREAD"
                elif branch_taint == "DATA" or rt == "DATA":
                    if var_taint.get(lhs) != "THREAD":
                        var_taint[lhs] = "DATA"
                else:
                    if lhs not in var_taint:
                        var_taint[lhs] = "UNIFORM"
                        uniform_vars.add(lhs)
        elif depth == 0 and tk.val in ("++", "--"):
            # check adjacent ID
            for cand in (idx - 1, idx + 1):
                if 0 <= cand < len(tokens) and tokens[cand].kind == "ID":
                    v = tokens[cand].val
                    if branch_taint != "UNIFORM" and var_taint.get(v) != "THREAD":
                        var_taint[v] = branch_taint
    # Also check declarations without '=' e.g. `int col[4], L[4];` or `float x;`
    if tokens[0].val in TYPE_KW or (len(tokens) > 1 and tokens[0].kind == "ID" and tokens[1].kind == "ID"):
        for idx, tk in enumerate(tokens):
            if tk.kind == "ID" and tk.val not in TYPE_KW and tk.val not in uniform_vars and tk.val not in var_taint:
                if idx > 0 and tokens[idx - 1].val not in (".", "->"):
                    if idx + 1 >= len(tokens) or tokens[idx + 1].val in (",", ";", "["):
                        var_taint[tk.val] = branch_taint if branch_taint != "UNIFORM" else "UNIFORM"
                        if var_taint[tk.val] == "UNIFORM":
                            uniform_vars.add(tk.val)


def stmt_contains_sync(stmt: Stmt, sync_funcs: Set[str]) -> bool:
    calls = stmt_calls(stmt)
    return bool(calls & sync_funcs)


class Analyzer:
    def __init__(self, funcs: Dict[str, FuncDef], sync_funcs: Set[str]):
        self.funcs = funcs
        self.sync_funcs = sync_funcs
        self.findings: List[Finding] = []
        self.sync_points: List[Tuple[str, int, str]] = []  # (kernel, line, via)

    def analyze_function(self, f: FuncDef, caller_chain: str = ""):
        var_taint: Dict[str, str] = {p: "UNIFORM" for p in f.params}
        uniform_vars: Set[str] = set(f.params) | UNIFORM_BUILTINS
        # Add template parameters from preceding tokens? Unknown uppercase constants treated uniform
        ast = Parser([Token("PUNCT", "{", f.start_line)] + f.body_tokens +
                     [Token("PUNCT", "}", f.end_line)]).parse_block()
        self._walk(ast, f.name, var_taint, uniform_vars,
                   cond_stack=[], loop_stack=[], branch_taint="UNIFORM",
                   caller_chain=caller_chain)

    def _check_sync_at(self, kernel: str, line: int, via: str,
                       cond_stack: List[Tuple[int, str, str, List[str]]],
                       loop_stack: List[Tuple[int, str, str, List[str], bool]]):
        self.sync_points.append((kernel, line, via))
        for cline, ckind, ctaint, creasons in cond_stack:
            if ctaint == "THREAD":
                self.findings.append(Finding(
                    "ERROR", kernel, line,
                    f"`{via}` at line {line} sits inside thread/warp-dependent `{ckind}` (line {cline}): {', '.join(creasons)}"
                ))
            elif ctaint == "DATA":
                self.findings.append(Finding(
                    "ERROR", kernel, line,
                    f"`{via}` at line {line} sits inside data-dependent `{ckind}` (line {cline}): {', '.join(creasons)}"
                ))
        for lline, lkind, ltaint, lreasons, has_sync in loop_stack:
            if not has_sync:
                continue
            if ltaint == "THREAD":
                self.findings.append(Finding(
                    "ERROR", kernel, line,
                    f"`{via}` at line {line} sits inside thread-dependent `{lkind}` loop (line {lline}): {', '.join(lreasons)}"
                ))
            elif ltaint == "DATA":
                self.findings.append(Finding(
                    "ERROR", kernel, line,
                    f"`{via}` at line {line} sits inside data-dependent `{lkind}` loop (line {lline}): {', '.join(lreasons)}"
                ))

    def _has_later_sync(self, stmts: List[Stmt], start_idx: int) -> bool:
        for s in stmts[start_idx + 1:]:
            if stmt_contains_sync(s, self.sync_funcs):
                return True
        return False

    def _walk(self, stmt: Stmt, kernel: str, var_taint: Dict[str, str],
              uniform_vars: Set[str],
              cond_stack: List[Tuple[int, str, str, List[str]]],
              loop_stack: List[Tuple[int, str, str, List[str], bool]],
              branch_taint: str, caller_chain: str):
        if isinstance(stmt, BlockStmt):
            for idx, s in enumerate(stmt.stmts):
                if isinstance(s, JumpStmt):
                    # return/goto exits the function, so any later sync in block or any enclosing sync loop is affected.
                    # break/continue only jumps within the innermost enclosing loop (if it contains a sync).
                    later_in_block = self._has_later_sync(stmt.stmts, idx)
                    innermost_has_sync = bool(loop_stack and loop_stack[-1][4])
                    any_sync_loop = any(lp[4] for lp in loop_stack)
                    if s.kind in ("return", "goto"):
                        affected = later_in_block or any_sync_loop
                    else:  # break / continue
                        affected = innermost_has_sync and (later_in_block or True)
                    if affected:
                        bad_conds = [(cl, ck, ct, cr) for (cl, ck, ct, cr) in cond_stack if ct != "UNIFORM"]
                        if bad_conds:
                            cl, ck, ct, cr = bad_conds[-1]
                            self.findings.append(Finding(
                                "ERROR", kernel, s.line,
                                f"non-uniform `{s.kind}` at line {s.line} (under {ct} `{ck}` line {cl}: {', '.join(cr)}) "
                                f"before reachable barrier"
                            ))
                elif isinstance(s, IfStmt):
                    # Check if 'then' or 'else' contains a non-uniform jump (return/break/continue)
                    # before a later sync in this block or innermost sync loop!
                    later = self._has_later_sync(stmt.stmts, idx)
                    innermost_has_sync = bool(loop_stack and loop_stack[-1][4])
                    any_sync_loop = any(lp[4] for lp in loop_stack)
                    self._check_conditional_jump_before_sync(
                        s, kernel, var_taint, uniform_vars,
                        later_in_block=later,
                        innermost_has_sync=innermost_has_sync,
                        any_sync_loop=any_sync_loop,
                    )
                self._walk(s, kernel, var_taint, uniform_vars,
                           cond_stack, loop_stack, branch_taint, caller_chain)
        elif isinstance(stmt, IfStmt):
            if stmt.is_constexpr:
                ctaint, creasons = "UNIFORM", []
            else:
                ctaint, creasons = expr_taint(stmt.cond_tokens, var_taint, uniform_vars)
            new_bt = branch_taint
            if ctaint == "THREAD" or new_bt == "THREAD":
                new_bt = "THREAD"
            elif ctaint == "DATA":
                new_bt = "DATA"
            new_stack = cond_stack if stmt.is_constexpr else cond_stack + [(stmt.line, "if", ctaint, creasons)]
            self._walk(stmt.then_stmt, kernel, dict(var_taint), set(uniform_vars),
                       new_stack, loop_stack, new_bt, caller_chain)
            if stmt.else_stmt:
                new_stack_e = cond_stack if stmt.is_constexpr else cond_stack + [(stmt.line, "else", ctaint, creasons)]
                self._walk(stmt.else_stmt, kernel, dict(var_taint), set(uniform_vars),
                           new_stack_e, loop_stack, new_bt, caller_chain)
        elif isinstance(stmt, LoopStmt):
            # Split header for `for (init; cond; step)` to update loop var taint
            lt = dict(var_taint)
            lu = set(uniform_vars)
            if stmt.kind == "for":
                parts: List[List[Token]] = [[]]
                d = 0
                for tk in stmt.header_tokens:
                    if tk.val in "([":
                        d += 1
                    elif tk.val in ")]":
                        d = max(0, d - 1)
                    if tk.val == ";" and d == 0:
                        parts.append([])
                    else:
                        parts[-1].append(tk)
                if parts:
                    update_var_taints(parts[0], lt, lu, branch_taint)
                hdr_taint, hdr_reasons = expr_taint(
                    (parts[1] if len(parts) > 1 else []) + (parts[2] if len(parts) > 2 else []),
                    lt, lu
                )
                init_taint, init_reasons = expr_taint(parts[0], lt, lu)
                if init_taint == "THREAD" or (init_taint == "DATA" and hdr_taint == "UNIFORM"):
                    hdr_taint = init_taint
                    hdr_reasons = list(dict.fromkeys(init_reasons + hdr_reasons))
            else:
                hdr_taint, hdr_reasons = expr_taint(stmt.header_tokens, lt, lu)

            has_sync = stmt_contains_sync(stmt.body, self.sync_funcs)
            new_bt = branch_taint
            if hdr_taint == "THREAD" or new_bt == "THREAD":
                new_bt = "THREAD"
            elif hdr_taint == "DATA" and new_bt == "UNIFORM":
                new_bt = "DATA"
            new_lstack = loop_stack + [(stmt.line, stmt.kind, hdr_taint, hdr_reasons, has_sync)]
            self._walk(stmt.body, kernel, lt, lu, cond_stack, new_lstack, new_bt, caller_chain)
        elif isinstance(stmt, SwitchStmt):
            ctaint, creasons = expr_taint(stmt.cond_tokens, var_taint, uniform_vars)
            new_stack = cond_stack + [(stmt.line, "switch", ctaint, creasons)]
            self._walk(stmt.body, kernel, dict(var_taint), set(uniform_vars),
                       new_stack, loop_stack, ctaint if ctaint != "UNIFORM" else branch_taint,
                       caller_chain)
        elif isinstance(stmt, ExprStmt):
            update_var_taints(stmt.tokens, var_taint, uniform_vars, branch_taint)
            for cname, cline in find_calls(stmt.tokens):
                if cname == "__syncthreads":
                    via = f"{caller_chain}__syncthreads" if caller_chain else "__syncthreads"
                    self._check_sync_at(kernel, cline, via, cond_stack, loop_stack)
                elif cname in self.sync_funcs and cname in self.funcs:
                    # Check the call site against cond_stack / loop_stack
                    via = f"{caller_chain}{cname}()->__syncthreads"
                    self._check_sync_at(kernel, cline, via, cond_stack, loop_stack)

    def _check_conditional_jump_before_sync(self, if_stmt: IfStmt, kernel: str,
                                            var_taint: Dict[str, str],
                                            uniform_vars: Set[str],
                                            later_in_block: bool,
                                            innermost_has_sync: bool,
                                            any_sync_loop: bool):
        if if_stmt.is_constexpr:
            return
        ctaint, creasons = expr_taint(if_stmt.cond_tokens, var_taint, uniform_vars)
        if ctaint == "UNIFORM":
            return

        def scan_jumps(s: Stmt, inside_subloop: bool = False):
            if isinstance(s, JumpStmt):
                if s.kind in ("return", "goto") and (later_in_block or any_sync_loop):
                    self.findings.append(Finding(
                        "ERROR", kernel, s.line,
                        f"conditional `{s.kind}` at line {s.line} (under {ctaint} `if` line {if_stmt.line}: {', '.join(creasons)}) "
                        f"before reachable barrier"
                    ))
                elif s.kind in ("break", "continue") and not inside_subloop and (later_in_block or innermost_has_sync):
                    self.findings.append(Finding(
                        "ERROR", kernel, s.line,
                        f"conditional `{s.kind}` at line {s.line} (under {ctaint} `if` line {if_stmt.line}: {', '.join(creasons)}) "
                        f"before reachable barrier"
                    ))
            elif isinstance(s, BlockStmt):
                for sub in s.stmts:
                    scan_jumps(sub, inside_subloop)
            elif isinstance(s, IfStmt):
                scan_jumps(s.then_stmt, inside_subloop)
                if s.else_stmt:
                    scan_jumps(s.else_stmt, inside_subloop)
            elif isinstance(s, LoopStmt):
                scan_jumps(s.body, True)

        scan_jumps(if_stmt.then_stmt)
        if if_stmt.else_stmt:
            scan_jumps(if_stmt.else_stmt)


def compute_sync_helpers(funcs: Dict[str, FuncDef]) -> Set[str]:
    sync_funcs: Set[str] = {"__syncthreads"}
    changed = True
    while changed:
        changed = False
        for fname, f in funcs.items():
            if fname in sync_funcs:
                continue
            calls = {c for c, _ in find_calls(f.body_tokens)}
            if calls & sync_funcs:
                sync_funcs.add(fname)
                changed = True
    return sync_funcs


def audit_cuda_source(src: str, pattern: str = r"(bp31_|q8)",
                      all_kernels: bool = False,
                      require_bp31: bool = False) -> Tuple[bool, List[str], List[Finding], List[Tuple[str, int, str]]]:
    tokens = tokenize_cuda(src)
    all_funcs = extract_functions(tokens)
    func_map = {f.name: f for f in all_funcs}
    sync_funcs = compute_sync_helpers(func_map)

    rx = re.compile(pattern, re.IGNORECASE)
    globals_all = [f for f in all_funcs if "__global__" in f.qualifiers]
    if all_kernels:
        targets = globals_all
    else:
        targets = [f for f in globals_all if rx.search(f.name)]

    # Also check any sync-containing __device__ helpers directly
    called_helpers: Set[str] = set()
    for f in targets:
        for cname, _ in find_calls(f.body_tokens):
            if cname in sync_funcs and cname != "__syncthreads" and cname in func_map:
                called_helpers.add(cname)

    analyzer = Analyzer(func_map, sync_funcs)
    checked_names: List[str] = []
    for hname in sorted(called_helpers):
        checked_names.append(f"[helper] {hname}")
        analyzer.analyze_function(func_map[hname], caller_chain=f"{hname}->")
    for f in targets:
        checked_names.append(f.name)
        analyzer.analyze_function(f)

    errors = [x for x in analyzer.findings if x.severity == "ERROR"]
    has_bp31 = any("bp31_" in f.name.lower() for f in globals_all)
    ok = (len(errors) == 0) and (not require_bp31 or has_bp31)
    if require_bp31 and not has_bp31:
        errors.append(Finding("ERROR", "<file>", 0, "No `bp31_*` __global__ kernels found in source"))
    return ok, checked_names, analyzer.findings, analyzer.sync_points


def run_self_tests() -> int:
    cases = [
        ("safe_uniform_early_return_and_loop", True, r"""
        __device__ __forceinline__ float blockReduceSum(float v, float* sh) {
            int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) sh[wid] = v;
            __syncthreads();
            if (wid == 0) {
                float t = (threadIdx.x < 4) ? sh[threadIdx.x] : 0.f;
                if (lane == 0) sh[0] = t;
            }
            __syncthreads();
            float r = sh[0];
            __syncthreads();
            return r;
        }
        __global__ void bp31_gemv_kernel(int n_in, int k_split) {
            const int k0 = (int)((long long)n_in * blockIdx.y / k_split);
            const int k1 = (int)((long long)n_in * (blockIdx.y + 1) / k_split);
            const int width = k1 - k0;
            if (width <= 0) return;
            for (int base = k0; base < k1; base += 1024) {
                int m = min(1024, k1 - base);
                for (int t = threadIdx.x; t < m; t += blockDim.x) {
                    // uniform load
                }
                __syncthreads();
                for (int t = (threadIdx.x >> 5) * 4; t < m; t += 16) {
                    for (int j = 0; j < 8; j++) {
                        int o = threadIdx.x + j;
                        if (o >= k_split) continue;
                    }
                }
                __syncthreads();
            }
        }
        """),
        ("bad_thread_conditional_sync", False, r"""
        __global__ void bp31_bad1_kernel(int n) {
            if (threadIdx.x < n) {
                __syncthreads();
            }
        }
        """),
        ("bad_helper_inside_warp_conditional", False, r"""
        __device__ float blockReduceSum(float v, float* sh) {
            __syncthreads();
            return sh[0];
        }
        __global__ void bp31_bad2_kernel(float* x) {
            __shared__ float sh[32];
            int wid = threadIdx.x >> 5;
            if (wid == 0) {
                x[0] = blockReduceSum(1.f, sh);
            }
        }
        """),
        ("bad_early_continue_in_sync_loop", False, r"""
        __global__ void bp31_bad3_kernel(int n_in, const int* L) {
            for (int base = 0; base < n_in; base += 1024) {
                if (L[threadIdx.x] == 0) continue;
                __syncthreads();
            }
        }
        """),
        ("bad_thread_loop_bound_around_sync", False, r"""
        __global__ void q8_bad4_kernel(int n) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                __syncthreads();
            }
        }
        """),
        ("bad_early_return_before_sync", False, r"""
        __global__ void q8_reduce_bad5_kernel(int n_out) {
            int row = blockIdx.x * 256 + threadIdx.x;
            if (row >= n_out) return;
            __syncthreads();
        }
        """),
    ]
    failed = 0
    for name, expected_ok, code in cases:
        ok, checked, findings, syncs = audit_cuda_source(code, require_bp31=False)
        status = "PASS" if ok == expected_ok else "FAIL"
        print(f"[self-test] {name}: {status} (expected ok={expected_ok}, got ok={ok}, checked={checked})")
        if ok != expected_ok:
            failed += 1
            for fd in findings:
                print(f"    {fd.severity} {fd.kernel}:{fd.line}: {fd.message}")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description="Static __syncthreads() divergence checker for cvllm CUDA kernels")
    ap.add_argument("--file", default="engine/src/kernels.cu", help="CUDA source file to audit")
    ap.add_argument("--pattern", default=r"(bp31_|q8)", help="Regex matching target __global__ kernel names")
    ap.add_argument("--all-kernels", action="store_true", help="Audit all __global__ kernels in file")
    ap.add_argument("--require-bp31", action="store_true", help="Fail if no bp31_* kernel exists yet")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests for the checker")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_tests())

    with open(args.file, "r", encoding="utf-8") as f:
        src = f.read()

    ok, checked, findings, syncs = audit_cuda_source(
        src, pattern=args.pattern, all_kernels=args.all_kernels,
        require_bp31=args.require_bp31,
    )
    print(f"check_syncthreads: file={args.file} pattern={args.pattern!r} all_kernels={args.all_kernels}")
    print(f"  checked ({len(checked)}): {', '.join(checked) if checked else '<none>'}")
    print(f"  barriers audited: {len(syncs)}")
    for k, ln, via in syncs:
        print(f"    - {k}:{ln} ({via})")
    errors = [x for x in findings if x.severity == "ERROR"]
    if errors:
        print(f"  ERRORS ({len(errors)}):")
        for e in errors:
            print(f"    [FAIL] {e.kernel}:{e.line}: {e.message}")
    else:
        print("  STATUS: PASS (0 __syncthreads() divergence errors)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
