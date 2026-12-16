#!/usr/bin/env python3
"""Patch 0014's SASS audit: in every kernel Inkling 2's decode graphs launch dependent (TF_INKLING2_PDL), nothing may
touch global memory before griddepcontrol.wait (ACQBULK in SASS) except an L2 prefetch of a static weight (CCTL.E.PF2),
no path may pass it (before it: no EXIT, and every branch lands at or before it, so the code past the wait is entered
through it alone), and launch_dependents (PREEXIT) must follow it.

usage: sass_audit.py NEW_DIR [CONTROL_CUBIN]   (NEW_DIR: inkling2_ops, inkling2_attn, exl3_experts fatbins)
The control cubin's early_read (an __ldg before the wait on purpose) must FAIL, showing the audit sees such a load.
"""
import re, subprocess, sys

PDL = {
    "inkling2_ops": ["tf_ink2_mix", "tf_ink2_rowdot", "tf_ink2_rowdot_r8", "tf_ink2_rowdot_r16", "tf_ink2_route", "tf_ink2_conv"]
    + [f"tf_ink2_q8dot_r{r}_c{c}" for r, c in [(1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (4, 2), (8, 2), (16, 2)]],
    "inkling2_attn": ["tf_ink2_prep_conv", "tf_ink2_prep_conv8", "tf_ink2_prep_conv4", "tf_ink2_rel_table"]
    + [f"tf_ink2_{k}{s}" for k in ("attn", "attn_db") for s in ("", "8", "4")] + ["tf_ink2_merge", "tf_ink2_merge4"],
    "exl3_experts": ["tf_exl3_grouped_dec_1"],
}
# opcodes that read or write memory other than the constant bank (LDC/LDCU: the kernel's parameters)
MEM = re.compile(r"^(LDG|LDGSTS|LDGDEPBAR|LD|LDL|LDS|LDSM|ST|STG|STL|STS|ATOM|ATOMG|ATOMS|RED|REDG|SULD|SUST|SUATOM|TEX|TLD|"
                 r"UBLKCP|UBLKRED|UTMALDG|UTMASTG|UTMAPF|UBLKPF|CCTL|MEMBAR|ERRBAR)(\.|$)")
EXITS = re.compile(r"^(EXIT|RET|KILL|BPT|BRX|JMX|CALL)(\.|$)")  # leave, or jump where the listing cannot tell
BRANCH = re.compile(r"^(BRA|JMP|BSSY|BREAK|SSY|PBK)(\.|$)")  # targets: an address operand
PREFETCH = "CCTL.E.PF2"


def functions(path):
    out = subprocess.run(["cuobjdump", "-sass", path], check=True, capture_output=True, text=True).stdout
    fns, cur = {}, None
    for line in out.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = m.group(1)
            fns[cur] = []
            continue
        m = re.match(r"\s+/\*[0-9a-f]{4}\*/\s+(.*?);", line)
        if cur and m:
            ins = m.group(1).strip()
            ins = re.sub(r"^@!?U?P[T0-9]+\s+", "", ins)  # predicate guard
            at = int(re.match(r"\s+/\*([0-9a-f]{4})\*/", line).group(1), 16)
            fns[cur].append((ins, line.strip(), at))
    return fns


def audit(name, ins):
    ops = [i.split()[0] for i, _, _ in ins]
    if "ACQBULK" not in ops:
        return False, "no ACQBULK (griddepcontrol.wait)", {}
    w = ops.index("ACQBULK")
    wait_at = ins[w][2]
    bad, prefetch = [], 0
    for i, line, _ in ins[:w]:
        op = i.split()[0]
        if op == PREFETCH:
            prefetch += 1
        elif MEM.match(op) or EXITS.match(op):
            bad.append(line)
        elif BRANCH.match(op):
            t = re.findall(r"0x([0-9a-f]+)", i)
            if not t or int(t[-1], 16) > wait_at:  # a jump past the wait
                bad.append(line)
    pre = ops.index("PREEXIT") if "PREEXIT" in ops else -1
    info = {"pre_wait": w, "prefetch": prefetch, "acqbulk": ops.count("ACQBULK"), "preexit_after": pre > w,
            "ldg_constant": sum(1 for o in ops if o.startswith("LDG.E") and "CONSTANT" in o)}
    if bad:
        return False, "before the wait: " + " | ".join(bad[:4]), info
    if pre < w:
        return False, "no PREEXIT (launch_dependents) after the wait", info
    return True, "ok", info


def main():
    d = sys.argv[1]
    ok_all, n = True, 0
    print("SASS pre-wait audit (sm_121): instructions before ACQBULK, global accesses among them, L2 prefetches of weights")
    for unit, names in PDL.items():
        fns = functions(f"{d}/{unit}.fatbin")
        for k in names:
            if k not in fns:
                print(f"  MISSING  {unit} {k}")
                ok_all = False
                continue
            ok, why, info = audit(k, fns[k])
            n += 1
            ok_all &= ok
            print(f"  {'ok  ' if ok else 'FAIL'} {k:28s} pre-wait instructions {info.get('pre_wait', '-'):>3}, "
                  f"global accesses before the wait 0{'' if ok else '!'}, weight L2 prefetches {info.get('prefetch', 0)}, "
                  f"PREEXIT after {info.get('preexit_after')}  {'' if ok else why}")
    if len(sys.argv) > 2:
        fns = functions(sys.argv[2])
        ok, why, _ = audit("early_read", fns["early_read"])
        print(f"  control early_read (an __ldg before the wait on purpose): {'FAIL as it must' if not ok else 'PASSED: the audit misses it!'}  {why}")
        ok_all &= not ok
    print(f"{n} dependent kernels audited: {'every one clean' if ok_all else 'FAILURES above'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
