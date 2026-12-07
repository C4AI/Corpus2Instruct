from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from corpus2instruct.config import AnyProjectConfig
from corpus2instruct.exporters import AlpacaExporter, MessagesExporter, PromptCompletionExporter
from corpus2instruct.models import SFTCandidate
from corpus2instruct.state import RunState


class CheckpointWriter:
    def __init__(
        self,
        run_dir: str | Path,
        state: RunState,
        config: AnyProjectConfig,
        shard_index: int = 0,
        shard_count: int = 1,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.state = state
        self.config = config
        self.root = self.run_dir / "checkpoints"
        self.formats = list(config.runtime.checkpoint.formats)
        self.shard_size = config.runtime.checkpoint.shard_size
        self.split = "train"
        self.shard_index = shard_index
        self.shard_count = shard_count
        # Partial files carry the writer's id so a sibling replica starting up
        # never sweeps away a file another worker is still filling.
        self._tmp_suffix = f".w{shard_index:03d}.tmp"
        self._active: dict[str, dict[str, Any]] = {}
        self._exporters = {
            "messages": MessagesExporter(),
            "prompt_completion": PromptCompletionExporter(),
            "alpaca": AlpacaExporter(),
        }
        self.cleanup_incomplete()

    def cleanup_incomplete(self) -> None:
        if not self.root.exists():
            return
        for path in self.root.glob(f"*/*/*{self._tmp_suffix}"):
            path.unlink(missing_ok=True)

    def _row(self, format_name: str, candidate: SFTCandidate) -> dict[str, Any]:
        if format_name == "canonical":
            return candidate.delivered_dump()
        return self._exporters[format_name].render(candidate)

    def _open(self, format_name: str) -> dict[str, Any]:
        active = self._active.get(format_name)
        if active is not None:
            return active
        shard_index = self.state.reserve_checkpoint_index(format_name, self.split)
        directory = self.root / format_name / self.split
        directory.mkdir(parents=True, exist_ok=True)
        final_path = directory / f"part-{shard_index:06d}.jsonl"
        tmp_path = final_path.with_suffix(final_path.suffix + self._tmp_suffix)
        handle = tmp_path.open("w", encoding="utf-8")
        active = {
            "index": shard_index,
            "final_path": final_path,
            "tmp_path": tmp_path,
            "handle": handle,
            "count": 0,
            "items": [],
        }
        self._active[format_name] = active
        return active

    def write(self, candidate: SFTCandidate) -> None:
        for format_name in self.formats:
            if self.state.checkpoint_item_exists(candidate.id, format_name, self.split):
                continue
            active = self._open(format_name)
            row_index = int(active["count"])
            active["handle"].write(json.dumps(self._row(format_name, candidate), ensure_ascii=False) + "\n")
            active["count"] = row_index + 1
            active["items"].append((candidate.id, row_index))
            if int(active["count"]) >= self.shard_size:
                self._finalize(format_name)

    def _finalize(self, format_name: str) -> None:
        active = self._active.pop(format_name, None)
        if active is None:
            return
        handle = active["handle"]
        handle.flush()
        handle.close()
        if int(active["count"]) == 0:
            Path(active["tmp_path"]).unlink(missing_ok=True)
            self.state.release_checkpoint_index(format_name, self.split, int(active["index"]))
            return
        Path(active["tmp_path"]).replace(active["final_path"])
        self.state.record_checkpoint_shard(
            format_name=format_name,
            split=self.split,
            shard_index=int(active["index"]),
            path=str(Path(active["final_path"]).relative_to(self.run_dir)),
            row_count=int(active["count"]),
            items=list(active["items"]),
        )

    def close(self) -> None:
        for format_name in list(self._active):
            self._finalize(format_name)

    def catch_up(self) -> int:
        # Collect first, write after. Writing while the SELECT cursor is still
        # open keeps this connection on the snapshot the cursor started from;
        # once another replica commits, every BEGIN IMMEDIATE in
        # reserve_checkpoint_index fails at once with SQLITE_BUSY_SNAPSHOT and
        # the resume dies after 20 attempts (CutIA run, job 14195_1).
        missing = [
            candidate
            for candidate in self.state.accepted_candidates(self.shard_index, self.shard_count)
            if any(
                not self.state.checkpoint_item_exists(candidate.id, format_name, self.split)
                for format_name in self.formats
            )
        ]
        written = 0
        for candidate in missing:
            self.write(candidate)
            written += 1
        self.close()
        return written
