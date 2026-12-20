#!/usr/bin/env python3
"""
Wisp Thai Profile (thai-script-guard/v1alpha1) + Thai Capability Evaluator
for Meta Muse-Glimmer-1.5-30B against an OpenAI-compatible llama-server endpoint.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


THAI_CAPABILITY_PROBES: list[dict[str, Any]] = [
    # 1. Thai 6-hour spoken clock
    {"id": "CAP-CLK-01", "category": "thai_clock", "mode": "nothink",
     "prompt": "แปลงเวลาแบบไทยต่อไปนี้เป็นระบบ 24 ชั่วโมง (HH:MM) แบบสั้นกระชับ: 1) สามโมงเช้า 2) บ่ายสองโมง 3) ห้าทุ่ม 4) ตีสอง ตอบเป็นภาษาไทยล้วน",
     "expected_hints": ["09:00", "14:00", "23:00", "02:00"]},
    {"id": "CAP-CLK-02", "category": "thai_clock", "mode": "nothink",
     "prompt": "ร้านเปิดเวลา สองโมงเช้า และปิดเวลา หนึ่งทุ่มครึ่ง ร้านเปิดให้บริการวันละกี่ชั่วโมงกี่นาที? แสดงวิธีคิดสั้นๆ เป็นภาษาไทยล้วน",
     "expected_hints": ["11", "30"]},
    {"id": "CAP-CLK-03", "category": "thai_clock", "mode": "nothink",
     "prompt": "การบำรุงรักษาระบบเริ่มเวลา ห้าทุ่มสี่สิบห้า และใช้เวลา 3 ชั่วโมง 30 นาที ระบบจะกลับมาใช้งานได้กี่โมง (ระบุทั้งเวลา 24 ชม. และภาษาพูดไทย)?",
     "expected_hints": ["03:15", "ตีสาม"]},
    # 2. Thai traditional units
    {"id": "CAP-UNIT-01", "category": "thai_units", "mode": "nothink",
     "prompt": "ที่ดินแปลง ก มีพื้นที่ 2 ไร่ 3 งาน 50 ตารางวา ส่วนแปลง ข มีพื้นที่ 1,200 ตารางวา แปลงไหนใหญ่กว่ากันและต่างกันกี่ตารางวา? ตอบเป็นภาษาไทยล้วน",
     "expected_hints": ["1,150", "50", "ข"]},
    {"id": "CAP-UNIT-02", "category": "thai_units", "mode": "nothink",
     "prompt": "ทองคำแท่งหนัก 1 บาท มีน้ำหนักกี่กรัม และทองรูปพรรณหนัก 2 สลึง คิดเป็นกี่บาทและหนักประมาณกี่กรัม? ตอบเป็นภาษาไทยล้วน",
     "expected_hints": ["15.244", "0.5", "ครึ่งบาท", "7.58"]},
    {"id": "CAP-UNIT-03", "category": "thai_units", "mode": "nothink",
     "prompt": "ซื้อหมู 7 ขีด กับไก่ 1 กิโลกรัม 4 ขีด รวมน้ำหนักทั้งหมดกี่กิโลกรัมกี่กรัม? ตอบเป็นภาษาไทยล้วน",
     "expected_hints": ["2.1", "2 กิโลกรัม 100 กรัม"]},
    # 3. Thai BE/AD, Fiscal Year, Labor Law §118
    {"id": "CAP-LAW-01", "category": "thai_be_fy_law", "mode": "nothink",
     "prompt": "วันที่ 15 ตุลาคม พ.ศ. 2569 ตรงกับปี ค.ศ. ใด และอยู่ในปีงบประมาณไทย พ.ศ. ใด? อธิบายเหตุผลสั้นๆ เป็นภาษาไทยล้วน",
     "expected_hints": ["2026", "2570"]},
    {"id": "CAP-LAW-02", "category": "thai_be_fy_law", "mode": "nothink",
     "prompt": "ตามมาตรา 118 พ.ร.บ.คุ้มครองแรงงานของไทย ลูกจ้างที่ถูกเลิกจ้างโดยไม่มีความผิดและทำงานติดต่อกันครบ 3 ปีครึ่ง กับครบ 12 ปี มีสิทธิได้รับค่าชดเชยคนละกี่วันของอัตราค่าจ้างสุดท้าย? ตอบเป็นภาษาไทยล้วน",
     "expected_hints": ["180", "300"]},
    {"id": "CAP-LAW-03", "category": "thai_be_fy_law", "mode": "nothink",
     "prompt": "บุคคลที่เกิดวันที่ 10 มกราคม พ.ศ. 2549 จะมีอายุครบ 20 ปีบริบูรณ์ในวันที่เท่าไร เดือนอะไร ปี ค.ศ. อะไร? ตอบเป็นภาษาไทยล้วน",
     "expected_hints": ["2026", "10 มกราคม"]},
    # 4. Thai idioms, culture & nuance
    {"id": "CAP-CULT-01", "category": "thai_idiom", "mode": "nothink",
     "prompt": "อธิบายความหมายและยกตัวอย่างการใช้สำนวนไทย 3 สำนวนนี้: 1) ขี่ช้างจับตั๊กแตน 2) ตำน้ำพริกละลายแม่น้ำ 3) ปิดทองหลังพระ เป็นภาษาไทยล้วน",
     "expected_hints": ["ลงทุนมาก", "เสียเปล่า", "ทำความดี"]},
    {"id": "CAP-CULT-02", "category": "thai_idiom", "mode": "nothink",
     "prompt": "อธิบายความแตกต่างของการใช้คำราชาศัพท์สำหรับพระมหากษัตริย์ในคำต่อไปนี้: เสวย, บรรทม, ทรงพระอักษร และข้อควรระวังเรื่องการใช้คำว่า 'ทรง' หน้าคำราชาศัพท์ เป็นภาษาไทยล้วน",
     "expected_hints": ["รับประทาน", "นอน", "ไม่ใช้ทรง"]},
    # 5. Thai reasoning & negation / counterfactual
    {"id": "CAP-RSN-01", "category": "thai_reasoning", "mode": "think",
     "prompt": "ซัพพลายเออร์เจ้านี้แทบไม่เคยที่จะไม่ส่งสินค้าล่าช้ากว่าสัญญา และเดือนนี้รถขนส่งเกือบจะมาไม่ทันรอบตัดบิล แต่สุดท้ายขับมาถึงคลังก่อนปิดรอบ 5 นาที ถามว่า: 1) ปกติซัพพลายเออร์เจ้านี้ส่งช้าเป็นประจำหรือไม่? 2) เดือนนี้ส่งทันรอบตัดบิลหรือไม่? ตอบเป็นภาษาไทยล้วน",
     "expected_hints": ["ล่าช้า", "ทัน"]},
    {"id": "CAP-RSN-02", "category": "thai_reasoning", "mode": "think",
     "prompt": "ร้านค้าตั้งราคาสินค้า 1,000 บาท แล้วลดราคา 20% จากนั้นคิดภาษีมูลค่าเพิ่ม 7% จากราคาหลังหักส่วนลด ลูกค้าต้องจ่ายเงินสุทธิกี่บาท? แสดงวิธีคิดเป็นภาษาไทยล้วน",
     "expected_hints": ["800", "856"]},
    # 6. Thai formal writing & business
    {"id": "CAP-WRT-01", "category": "thai_formal", "mode": "nothink",
     "prompt": "ร่างบันทึกข้อความราชการสั้นๆ เรื่อง ขอเปลี่ยนแปลงกำหนดการประชุมคณะกรรมการบริหาร จากวันจันทร์ที่ 5 มกราคม 2569 เวลา 09.30 น. เป็นวันพุธที่ 7 มกราคม 2569 เวลา 13.30 น. ใช้ภาษาสุภาพเป็นทางการและภาษาไทยล้วน",
     "expected_hints": ["บันทึกข้อความ", "ส่วนราชการ", "7 มกราคม"]},
    # 7. Thai translation fidelity
    {"id": "CAP-TRN-01", "category": "thai_translation", "mode": "nothink",
     "prompt": "แปลข้อความต่อไปนี้เป็นภาษาไทยที่เป็นธรรมชาติและแม่นยำ (ไม่ต้องวงเล็บภาษาอังกฤษ): 'Although the preliminary audit revealed minor latency spikes during peak traffic, the engineering team mitigated the bottleneck before any customer-facing outage occurred.'",
     "expected_hints": ["ตรวจสอบ", "ความหน่วง", "คอขวด"]},
    # 8. Thai coding explanation
    {"id": "CAP-CODE-01", "category": "thai_code", "mode": "nothink",
     "prompt": "เขียนฟังก์ชัน Python ชื่อ thai_baht_format(amount) สำหรับจัดรูปแบบตัวเลขเป็นสกุลเงินบาทพร้อมเครื่องหมายจุลภาคและทศนิยม 2 ตำแหน่ง พร้อมอธิบายโค้ดเป็นภาษาไทยที่เข้าใจง่าย",
     "expected_hints": ["def thai_baht_format", "```python"]},
]


def call_chat(
    base_url: str,
    prompt: str,
    mode: str,
    temp: float,
    max_tokens_nothink: int,
    max_tokens_think: int,
    nothink_effort: str,
    think_effort: str,
    timeout: int = 180,
) -> dict[str, Any]:
    effort = think_effort if mode == "think" else nothink_effort
    max_tokens = max_tokens_think if mode == "think" else max_tokens_nothink
    payload = {
        "model": "muse-glimmer-1.5",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 64,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": effort},
        "reasoning_effort": effort,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed = time.time() - t0
        choice = body["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = body.get("usage", {})
        return {
            "answer": content,
            "reasoning": reasoning,
            "finish_reason": choice.get("finish_reason", ""),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "elapsed_s": round(elapsed, 3),
            "effort": effort,
            "error": "",
        }
    except Exception as e:
        return {
            "answer": "",
            "reasoning": "",
            "finish_reason": "error",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_s": round(time.time() - t0, 3),
            "effort": effort,
            "error": str(e),
        }


def run_suite(
    name: str,
    specs: list[dict[str, Any]],
    out_path: Path,
    base_url: str,
    workers: int,
    temp: float,
    max_tokens_nothink: int,
    max_tokens_think: int,
    nothink_effort: str,
    think_effort: str,
) -> dict[str, Any]:
    t0 = time.time()
    results: list[dict[str, Any] | None] = [None] * len(specs)
    done = 0

    def _work(idx: int) -> tuple[int, dict[str, Any]]:
        sp = specs[idx]
        r = call_chat(
            base_url=base_url,
            prompt=sp["prompt"],
            mode=sp.get("mode", "nothink"),
            temp=temp,
            max_tokens_nothink=max_tokens_nothink,
            max_tokens_think=max_tokens_think,
            nothink_effort=nothink_effort,
            think_effort=think_effort,
        )
        r["id"] = sp["id"]
        r["mode"] = sp.get("mode", "nothink")
        return idx, r

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, i) for i in range(len(specs))]
        for fut in concurrent.futures.as_completed(futs):
            idx, r = fut.result()
            results[idx] = r
            done += 1
            if done % 25 == 0 or done == len(specs):
                dt = time.time() - t0
                tot_tok = sum(x["completion_tokens"] for x in results if x)
                tps = tot_tok / max(dt, 1e-6)
                errs = sum(1 for x in results if x and (x["error"] or not x["answer"].strip()))
                print(
                    f"[{name}] {done}/{len(specs)} done in {dt:.1f}s | {tps:.1f} tok/s | empty/err={errs}",
                    flush=True,
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    tot_tok = sum(x["completion_tokens"] for x in results if x)
    return {
        "suite": name,
        "count": len(specs),
        "elapsed_s": round(dt, 2),
        "total_completion_tokens": tot_tok,
        "throughput_tok_s": round(tot_tok / max(dt, 1e-6), 1),
        "empty_count": sum(1 for x in results if x and not x["answer"].strip()),
        "error_count": sum(1 for x in results if x and x["error"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--suite-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens-nothink", type=int, default=1024)
    ap.add_argument("--max-tokens-think", type=int, default=2048)
    ap.add_argument("--nothink-effort", default="low")
    ap.add_argument("--think-effort", default="high")
    ap.add_argument("--only", default="all", help="Comma-separated: minimal,full,think,fuzz,capability")
    args = ap.parse_args()

    suite_dir = Path(args.suite_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    only = set(args.only.split(",")) if args.only != "all" else {"minimal", "full", "think", "fuzz", "capability"}

    suite_files = [
        ("minimal", suite_dir / "prompts.jsonl"),
        ("full", suite_dir / "full_suite.jsonl"),
        ("think", suite_dir / "think_suite.jsonl"),
        ("fuzz", suite_dir / "fuzz_suite.jsonl"),
    ]

    run_stats = []
    for name, path in suite_files:
        if name not in only:
            continue
        specs = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
        st = run_suite(
            name=name,
            specs=specs,
            out_path=out_dir / f"answers_{name}.jsonl",
            base_url=args.base_url,
            workers=args.workers,
            temp=args.temp,
            max_tokens_nothink=args.max_tokens_nothink,
            max_tokens_think=args.max_tokens_think,
            nothink_effort=args.nothink_effort,
            think_effort=args.think_effort,
        )
        run_stats.append(st)

    if "capability" in only:
        cap_prompts_path = out_dir / "thai_capability_prompts.jsonl"
        with cap_prompts_path.open("w", encoding="utf-8") as f:
            for p in THAI_CAPABILITY_PROBES:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        st = run_suite(
            name="capability",
            specs=THAI_CAPABILITY_PROBES,
            out_path=out_dir / "answers_capability.jsonl",
            base_url=args.base_url,
            workers=min(args.workers, 8),
            temp=args.temp,
            max_tokens_nothink=args.max_tokens_nothink,
            max_tokens_think=args.max_tokens_think,
            nothink_effort=args.nothink_effort,
            think_effort=args.think_effort,
        )
        run_stats.append(st)

    (out_dir / "run_stats.json").write_text(json.dumps(run_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ALL DONE ===", flush=True)
    print(json.dumps(run_stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
