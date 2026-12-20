#!/usr/bin/env python3
"""
Deterministic grader for suites/thai-erp-business-v1alpha1 (40 Thai ERP & Business cases).
Checks BOTH:
  1. Domain accuracy (normalized Thai digits ๐-๙ -> 0-9, required calculation/rule groups, forbidden trap answers)
  2. Thai Script Purity (zero foreign script leaks, glued EN-TH count)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def is_thai(cp: int) -> bool:
    return 0x0E00 <= cp <= 0x0E7F


def is_foreign(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x3040 <= cp <= 0x30FF)
        or (0xAC00 <= cp <= 0xD7AF)
        or (0x0400 <= cp <= 0x04FF)
        or (0x0600 <= cp <= 0x06FF)
        or (0x0900 <= cp <= 0x0D7F)
        or (0x1000 <= cp <= 0x109F)
        or (0x1780 <= cp <= 0x17FF)
        or (0x1F000 <= cp <= 0x1F02F)
    )


def has_foreign(s: str) -> bool:
    return any(is_foreign(ord(c)) for c in s)


def has_glued(s: str) -> bool:
    for i in range(len(s) - 1):
        a, b = ord(s[i]), ord(s[i + 1])
        a_en = (65 <= a <= 90) or (97 <= a <= 122)
        b_en = (65 <= b <= 90) or (97 <= b <= 122)
        if (is_thai(a) and b_en) or (a_en and is_thai(b)):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    specs = [json.loads(l) for l in Path(args.prompts).open(encoding="utf-8") if l.strip()]
    ans = [json.loads(l) for l in Path(args.answers).open(encoding="utf-8") if l.strip()]
    assert len(specs) == len(ans), f"Mismatch: {len(specs)} prompts vs {len(ans)} answers"

    by_cat: dict[str, dict[str, int]] = {}
    details = []
    n_acc_pass = 0
    n_clean = 0
    n_glued = 0
    n_both = 0

    for sp, ar in zip(specs, ans):
        raw = (ar.get("answer") or "").strip()
        norm = raw.translate(THAI_DIGITS)
        cat = sp["category"]
        by_cat.setdefault(cat, {"total": 0, "acc_pass": 0, "clean": 0, "both": 0})
        by_cat[cat]["total"] += 1

        missing_groups = []
        for grp in sp.get("must_match_any", []):
            if not any(tok in norm for tok in grp):
                missing_groups.append(grp)
        forbid_hits = [f for f in sp.get("forbid", []) if f in norm]

        acc_ok = bool(raw) and (len(missing_groups) == 0) and (len(forbid_hits) == 0)
        fl = has_foreign(raw)
        gl = has_glued(raw)
        clean_ok = bool(raw) and (not fl)

        if acc_ok:
            n_acc_pass += 1
            by_cat[cat]["acc_pass"] += 1
        if clean_ok:
            n_clean += 1
            by_cat[cat]["clean"] += 1
        if gl:
            n_glued += 1
        if acc_ok and clean_ok and not gl:
            n_both += 1
            by_cat[cat]["both"] += 1

        details.append({
            "id": sp["id"],
            "category": cat,
            "acc_ok": acc_ok,
            "foreign_leak": fl,
            "glued_en_th": gl,
            "missing_groups": missing_groups,
            "forbid_hits": forbid_hits,
            "snippet": raw[:180].replace("\n", " "),
        })

    n = len(specs)
    summary = {
        "profile": "thai-erp-business/v1alpha1",
        "total": n,
        "acc_pass": n_acc_pass,
        "acc_pct": round(100.0 * n_acc_pass / n, 2),
        "script_clean_pct": round(100.0 * n_clean / n, 2),
        "glued_en_th_pct": round(100.0 * n_glued / n, 2),
        "strict_pass": n_both,
        "strict_pct": round(100.0 * n_both / n, 2),
        "by_category": {
            k: {
                "total": v["total"],
                "acc_pass": v["acc_pass"],
                "acc_pct": round(100.0 * v["acc_pass"] / v["total"], 1),
                "clean_pct": round(100.0 * v["clean"] / v["total"], 1),
            }
            for k, v in by_cat.items()
        },
        "failures": [d for d in details if not (d["acc_ok"] and not d["foreign_leak"])],
    }

    print(
        f"thai-erp-business/v1alpha1: acc={n_acc_pass}/{n} ({summary['acc_pct']:.1f}%) | "
        f"script_clean={summary['script_clean_pct']:.1f}% | glued={summary['glued_en_th_pct']:.1f}% | "
        f"strict={n_both}/{n} ({summary['strict_pct']:.1f}%)"
    )
    for k, v in summary["by_category"].items():
        print(f"  {k:22s}: {v['acc_pass']}/{v['total']} ({v['acc_pct']:.1f}%) | clean={v['clean_pct']:.1f}%")
    if summary["failures"]:
        print("Failures:")
        for d in summary["failures"]:
            print(f"  {d['id']} [{d['category']}] acc={d['acc_ok']} fl={d['foreign_leak']} miss={d['missing_groups']} forbid={d['forbid_hits']}")

    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
