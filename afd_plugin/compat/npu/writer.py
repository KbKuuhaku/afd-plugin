import json
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from typing import Any, ClassVar


class WorkerMode(StrEnum):
    LAYERED_EAGER = auto()
    LAYERED_GRAPH = auto()
    MEGA_EAGER = auto()
    MEGA_GRAPH = auto()


@dataclass(slots=True)
class TxRecord:
    seq: int
    mode: WorkerMode
    attn_rank: int
    attn_seq: int
    ffn_rank: int
    ffn_world_rank: int
    layer_idx: int
    tokens: int
    group_list: list[int]
    total_time: float
    table: ClassVar[str] = "tx"

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "mode": self.mode,
            "attn_rank": self.attn_rank,
            "attn_seq": self.attn_seq,
            "ffn_rank": self.ffn_rank,
            "ffn_world_rank": self.ffn_world_rank,
            "layer_idx": self.layer_idx,
            "tokens": self.tokens,
            "group_list": self.group_list,
            "total_time": self.total_time,
        }


@dataclass(slots=True)
class StageRecord:
    seq: int
    ffn_world_rank: int
    recv_ms: float
    w13_ms: float
    w2_ms: float
    send_ms: float
    table: ClassVar[str] = "stage"

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "ffn_world_rank": self.ffn_world_rank,
            "recv_ms": self.recv_ms,
            "w13_ms": self.w13_ms,
            "w2_ms": self.w2_ms,
            "send_ms": self.send_ms,
        }


QueueItem = tuple[list[TxRecord], list[StageRecord]]


class JsonBackgroundWriter:
    def __init__(self, root: Path, world_rank: int) -> None:
        self.root = root
        self.world_rank = world_rank
        self.queue = SimpleQueue[QueueItem | None]()
        self._close = False

        self.thread = Thread(
            target=self._run,
            name=f"afd-ffn-prof-r{world_rank}",
            daemon=True,
        )
        self.thread.start()

    def write_batch(
        self,
        tx_batch: list[TxRecord],
        stage_batch: list[StageRecord],
    ) -> None:
        if self._close:
            return
        self.queue.put((tx_batch, stage_batch))

    def close(self) -> None:
        if self._close:  # avoid double close
            return
        self._close = True
        self.queue.put(None)  # finish
        self.thread.join(timeout=5.0)

    def _run(self) -> None:
        tx_file = Path(self.root) / f"tx_rank{self.world_rank}.jsonl"
        stage_file = Path(self.root) / f"stage_rank{self.world_rank}.jsonl"

        with (
            tx_file.open("a") as tx_io,
            stage_file.open("a") as stage_io,
        ):
            while (item := self.queue.get()) is not None:
                tx_batch, stage_batch = item

                tx_io.writelines(json.dumps(t.to_dict()) + "\n" for t in tx_batch)
                tx_io.flush()

                if not stage_batch:
                    continue
                stage_io.writelines(json.dumps(s.to_dict()) + "\n" for s in stage_batch)
                stage_io.flush()
