"""
Quality harness for repeated YouTube summarizer runs.

This script exercises the real pipeline against one or more videos and checks
whether each generated report is complete enough to be accepted.
"""
import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from main import YouTubeSummarizer


DEFAULT_URLS = [
    "https://www.youtube.com/watch?v=BacJ6sEhqMo",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeated quality checks for video summaries.")
    parser.add_argument("urls", nargs="*", help="YouTube URLs to test. Defaults to the known regression video.")
    parser.add_argument("--from-file", help="Optional UTF-8 text file containing one URL per line.")
    parser.add_argument("--repeat", type=int, default=2, help="Number of runs per URL.")
    parser.add_argument("--no-translate", action="store_true", help="Disable model translation for non-Chinese subtitles.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show verbose pipeline logs.")
    parser.add_argument("--min-report-chars", type=int, default=800, help="Minimum accepted markdown length.")
    parser.add_argument("--min-key-points", type=int, default=3, help="Minimum accepted key point count.")
    parser.add_argument("--min-sections", type=int, default=3, help="Minimum accepted section count.")
    parser.add_argument("--min-topics", type=int, default=3, help="Minimum accepted topic count.")
    parser.add_argument("--output-dir", default="harness_runs", help="Directory for copied reports and JSON results.")
    return parser.parse_args()


def load_urls(args: argparse.Namespace) -> list[str]:
    urls = list(args.urls)
    if args.from_file:
        path = Path(args.from_file)
        urls.extend(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    return urls or DEFAULT_URLS


def evaluate_markdown(markdown: str, args: argparse.Namespace) -> dict[str, Any]:
    headings = set(re.findall(r"^##\s+(.+?)\s*$", markdown, flags=re.MULTILINE))
    key_points = count_list_items_under_heading(markdown, "关键信息")
    sections = len(re.findall(r"^###\s+", markdown, flags=re.MULTILINE))
    topics = count_topics(markdown)
    summary = extract_section(markdown, "核心观点总结")
    replacement_chars = markdown.count("\ufffd")
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", markdown))
    cjk_ratio = cjk_chars / max(1, len(markdown))

    checks = {
        "has_title": markdown.lstrip().startswith("# "),
        "has_required_headings": {"核心观点总结", "关键信息", "分章节内容", "主要话题"}.issubset(headings),
        "report_chars_ok": len(markdown) >= args.min_report_chars,
        "summary_ok": len(summary) >= 60,
        "key_points_ok": key_points >= args.min_key_points,
        "sections_ok": sections >= args.min_sections,
        "topics_ok": topics >= args.min_topics,
        "no_replacement_chars": replacement_chars == 0,
        "mostly_chinese": cjk_ratio >= 0.25,
    }

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "chars": len(markdown),
            "summary_chars": len(summary),
            "key_points": key_points,
            "sections": sections,
            "topics": topics,
            "replacement_chars": replacement_chars,
            "cjk_ratio": round(cjk_ratio, 3),
        },
    }


def evaluate_alignment(analysis: dict[str, Any] | None, markdown: str) -> dict[str, Any]:
    if not analysis:
        return {
            "passed": False,
            "checks": {"has_analysis_result": False},
            "metrics": {},
        }

    key_points = analysis.get("key_points") or []
    sections = analysis.get("sections") or []
    topics = analysis.get("topics") or []
    summary = str(analysis.get("summary") or "").strip()
    title = str(analysis.get("title") or "").strip()

    markdown_key_points = count_list_items_under_heading(markdown, "关键信息")
    markdown_sections = len(re.findall(r"^###\s+", markdown, flags=re.MULTILINE))
    markdown_topics = count_topics(markdown)

    checks = {
        "has_analysis_result": True,
        "title_rendered": not title or markdown.lstrip().startswith(f"# {title}"),
        "summary_rendered": not summary or summary in markdown,
        "key_point_count_aligned": markdown_key_points == len(key_points),
        "section_count_aligned": markdown_sections == len(sections),
        "topic_count_aligned": markdown_topics == len(topics),
        "section_titles_rendered": all(str(section.get("title") or "").strip() in markdown for section in sections),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "analysis_key_points": len(key_points),
            "markdown_key_points": markdown_key_points,
            "analysis_sections": len(sections),
            "markdown_sections": markdown_sections,
            "analysis_topics": len(topics),
            "markdown_topics": markdown_topics,
        },
    }


def extract_section(markdown: str, heading: str) -> str:
    pattern = rf"^##\s+{re.escape(heading)}\s*$([\s\S]*?)(?=^##\s+|\Z)"
    match = re.search(pattern, markdown, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def count_list_items_under_heading(markdown: str, heading: str) -> int:
    section = extract_section(markdown, heading)
    return len(re.findall(r"^-\s+", section, flags=re.MULTILINE))


def count_topics(markdown: str) -> int:
    section = extract_section(markdown, "主要话题")
    if not section:
        return 0
    return len([item for item in re.split(r"[、,\n]+", section) if item.strip()])


def write_run_artifacts(
    output_root: Path,
    video_id: str,
    run_index: int,
    markdown: str,
    analysis: dict[str, Any] | None,
    raw_response: str | None,
    attempts: list[dict[str, Any]],
) -> dict[str, str]:
    run_dir = output_root / f"{video_id}_run{run_index}"
    run_dir.mkdir(parents=True, exist_ok=True)

    markdown_path = run_dir / "markdown.md"
    analysis_path = run_dir / "analysis.json"
    raw_path = run_dir / "raw_response.txt"
    attempts_path = run_dir / "attempts.json"

    markdown_path.write_text(markdown, encoding="utf-8")
    analysis_path.write_text(json.dumps(analysis or {}, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_path.write_text(raw_response or "", encoding="utf-8")
    attempts_path.write_text(json.dumps(sanitize_attempts(attempts), ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "markdown": str(markdown_path),
        "analysis": str(analysis_path),
        "raw_response": str(raw_path),
        "attempts": str(attempts_path),
    }


def sanitize_attempts(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized = []
    for attempt in attempts:
        sanitized.append({
            "attempt": attempt.get("attempt"),
            "temperature": attempt.get("temperature"),
            "raw_response_chars": len(attempt.get("raw_response") or ""),
            "complete": attempt.get("complete"),
            "parsed": attempt.get("parsed"),
        })
    return sanitized


def main() -> int:
    args = parse_args()
    urls = load_urls(args)
    output_root = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root.mkdir(parents=True, exist_ok=True)

    summarizer = YouTubeSummarizer(verbose=args.verbose)
    if not summarizer.initialize():
        print("Harness failed: summarizer initialization failed.")
        return 1

    results = []
    failures = 0
    for url in urls:
        video_id = summarizer.extractor.extract_video_id(url) or "unknown"
        for run_index in range(1, max(1, args.repeat) + 1):
            print(f"[{video_id}] run {run_index}/{args.repeat}")
            success = summarizer.process_video(url, translate_to_chinese=not args.no_translate)
            markdown_path = Path("archive") / f"{video_id}.md"
            artifact_paths = {}
            evaluation = {"passed": False, "checks": {}, "metrics": {}}
            alignment = {"passed": False, "checks": {}, "metrics": {}}

            if success and markdown_path.exists():
                markdown = summarizer.last_markdown_content or markdown_path.read_text(encoding="utf-8")
                analysis = summarizer.last_analysis_result
                evaluation = evaluate_markdown(markdown, args)
                alignment = evaluate_alignment(analysis, markdown)
                raw_response = getattr(summarizer.analyzer, "last_raw_analysis_response", None)
                attempts = getattr(summarizer.analyzer, "last_analysis_attempts", [])
                artifact_paths = write_run_artifacts(
                    output_root,
                    video_id,
                    run_index,
                    markdown,
                    analysis,
                    raw_response,
                    attempts,
                )
                legacy_copy = output_root / f"{video_id}_run{run_index}.md"
                shutil.copyfile(markdown_path, legacy_copy)
                artifact_paths["legacy_markdown_copy"] = str(legacy_copy)

            passed = bool(success and evaluation["passed"] and alignment["passed"])
            failures += 0 if passed else 1
            results.append(
                {
                    "url": url,
                    "video_id": video_id,
                    "run": run_index,
                    "pipeline_success": success,
                    "quality_passed": evaluation["passed"],
                    "alignment_passed": alignment["passed"],
                    "metrics": evaluation["metrics"],
                    "checks": evaluation["checks"],
                    "alignment_metrics": alignment["metrics"],
                    "alignment_checks": alignment["checks"],
                    "artifacts": artifact_paths,
                }
            )

            status = "PASS" if passed else "FAIL"
            print(f"  {status}: quality={evaluation['metrics']} alignment={alignment['metrics']}")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_runs": len(results),
        "failed_runs": failures,
        "results": results,
    }
    results_path = output_root / "results.json"
    results_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nHarness results: {results_path}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
