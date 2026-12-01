"""Command line: `python -m carbocurator run` (curate the configured corpus) and `draw-graph`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from carbocurator import config
from carbocurator.console import _print_msg
from carbocurator.llm import DEFAULT_METER
from carbocurator.registry import line_hash_check, update_curated_status, validate_schema
from carbocurator.schemas import INPUT_SCHEMA
from carbocurator.state import build_agent_state_from_input_obj


def run_corpus(input_path: Path, curation_dir: Path) -> None:
    """Curate every article of `input_path` into `curation_dir`, resuming via curated_list.jsonl."""
    from carbocurator.graph import build_graph

    curation_dir.mkdir(parents=True, exist_ok=True)
    list_path = curation_dir / config.LIST_NAME
    app = build_graph(curation_dir)


    processed_count = 0
    error_count = 0

    # Count total articles in input file
    total_articles = 0
    with open(input_path, "r", encoding="utf-8") as inputf:
        total_articles = sum(1 for _ in inputf)

    print("Biomarker Curation Agent (pre-release version)")
    print(f"{'='*80}")
    print(f"Input path:  {input_path}")
    print(f"Output dir: {curation_dir}")
    print(f"Records in queue: {total_articles}")
    print("Note: To rerun from a specific record: delete lines in <output dir>/curated_list.jsonl")
    print(f"{'='*80}")

    try:
        list_path.parent.mkdir(parents=True, exist_ok=True)
        list_path.touch(exist_ok=True)

        with open(input_path, "r", encoding="utf-8") as inputf:
            for current_line, line in enumerate(inputf, start=1):
                print(f"\n{'─'*80}")
                print(f"- Processing record idx={current_line}")

                try:
                    input_json = json.loads(line)
                except json.JSONDecodeError as e:
                    _print_msg("ERROR", f"[ERROR] Line {current_line}: Invalid JSON - {e}")
                    error_count += 1
                    continue

                try:
                    registration = line_hash_check(line, list_path, inputs=input_json)
                except Exception as e:
                    _print_msg("ERROR", f"[ERROR] Line {current_line}: Unable to register curated entry - {e}")
                    import traceback
                    traceback.print_exc()
                    error_count += 1
                    continue

                action = registration.get("action", "process")
                record = registration.get("record", {})
                ingest_hash = registration.get("ingest_hash", "")
                article_index = registration.get("record_index", current_line - 1)
                article_number = article_index + 1
                processing_id = record.get("processing_id", input_json.get("processing_id", f"line-{current_line}"))
                pmid = record.get("pmid", input_json.get("pmid", "unknown"))

                if action == "skip":
                    _print_msg("INFO", f"[SKIP] PMID {pmid} already processed with matching content (article #{article_number}).")
                    processed_count += 1
                    continue

                # Validate schema before running the agent
                check2 = validate_schema(input_json, INPUT_SCHEMA)
                if check2 != "valid":
                    _print_msg("ERROR", f"[ERROR] Line {current_line}: Invalid schema - {check2}")
                    update_curated_status(processing_id, pmid, list_path, "error", ingest_hash=ingest_hash)
                    error_count += 1
                    continue

                _print_msg("INFO", f"Processing {processing_id} PMID:{pmid} ({article_number}/{total_articles})")

                agent_state = build_agent_state_from_input_obj(
                    input_json,
                    ingest_hash=ingest_hash,
                    article_index=article_index,
                )

                try:
                    final_state = None
                    for s in app.stream(agent_state, stream_mode="updates"): # eval: "values", "updates", "debug"
                        #print(s)
                        pass
                        
                    _print_msg("INFO", f"Completed processing {processing_id} PMID:{pmid}")
                    processed_count += 1
                    update_curated_status(processing_id, pmid, list_path, "completed", ingest_hash=ingest_hash)
                    
                except Exception as e:
                    print(f"[ERROR] Pipeline failed for PMID {pmid}: {e}")
                    import traceback
                    traceback.print_exc()
                    update_curated_status(processing_id, pmid, list_path, "error", ingest_hash=ingest_hash)
                    error_count += 1

                if processed_count % 10 == 0:
                    print(f"\n{'='*80}")
                    print(f"PROGRESS: {processed_count} processed, {error_count} errors")
                    print(f"{'='*80}\n")

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Manual stop requested.")

    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        import traceback
        traceback.print_exc()

    finally:
        print(f"\n\n{'='*80}")
        print("PIPELINE COMPLETE")
        print(f"{'='*80}")
        print(f"Total processed: {processed_count}")
        print(f"Total errors: {error_count}")
        print(f"Output directory: {curation_dir}")
        print(f"Curated list path: {list_path}")
        print(f"LLM usage: {DEFAULT_METER.summary()}")
        print(f"{'='*80}\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="carbocurator", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="curate paths.input_abstracts into paths.curation_output_dir (config.yaml)")
    draw = sub.add_parser("draw-graph", help="render the graph diagram (needs network: mermaid.ink)")
    draw.add_argument("--out", type=Path, default=config.REPO_ROOT / "doc" / "graph_diagram.png")
    args = parser.parse_args(argv)

    if args.command == "run":
        run_corpus(config.input_path, config.curation_dir)
    elif args.command == "draw-graph":
        from carbocurator.graph import draw_graph
        draw_graph(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
