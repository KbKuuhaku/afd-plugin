from __future__ import annotations

import os
from collections import defaultdict, deque
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import torch

from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology, CAMAsyncAFDConnector

from .writer import JsonBackgroundWriter, StageRecord, TxRecord, WorkerMode


class ModelRunner(Protocol):
    effective_mode: str
    connector: CAMAsyncAFDConnector
    layer_ids: Sequence[int]


DEFAULT_AFD_FFN_PROFILE_DIR = "/tmp/profiles/ffn_events"
MIN_AFD_FFN_PROFILE_RECORDER_CAPACITY = 128


def create_ffn_profile_recorder(
    runner: ModelRunner,
) -> AbstractContextManager[FFNProfileRecorder | None]:
    recorder_enabled = int(os.getenv("AFD_FFN_PROFILE_RECORDER", "0"))
    if not recorder_enabled:
        return nullcontext()

    topology = runner.connector.topology

    # Json background writer
    root = Path(os.getenv("AFD_FFN_PROFILE_DIR", DEFAULT_AFD_FFN_PROFILE_DIR))
    root.mkdir(parents=True, exist_ok=True)
    writer = JsonBackgroundWriter(root, topology.world_rank)

    return FFNProfileRecorder(
        capacity=max(MIN_AFD_FFN_PROFILE_RECORDER_CAPACITY, 2 * len(runner.layer_ids)),
        topology=topology,
        mode=get_worker_mode(runner),
        writer=writer,
    )


def get_worker_mode(runner: ModelRunner) -> WorkerMode:
    is_graph = runner.effective_mode == "full"
    is_mega = runner.connector.extra_info.ffn_mega_moe

    if is_mega:
        return WorkerMode.MEGA_GRAPH if is_graph else WorkerMode.MEGA_EAGER

    return WorkerMode.LAYERED_GRAPH if is_graph else WorkerMode.LAYERED_EAGER


@dataclass(slots=True)
class ProfileSlot:
    events: tuple[torch.npu.Event, ...]
    group_list: torch.Tensor
    meta_list: torch.Tensor  # [tokens, src_rank, layer_idx]
    seq: int = -1

    def to_tx_record(
        self,
        mode: WorkerMode,
        attn_seq: int,
        ffn_rank: int,
        ffn_world_rank: int,
    ) -> TxRecord:
        tokens, attn_rank, layer_idx, _attn_seq = self.meta_list.tolist()
        group_list = self.group_list.tolist()

        return TxRecord(
            seq=self.seq,
            mode=mode,
            attn_rank=attn_rank,
            ffn_rank=ffn_rank,
            attn_seq=attn_seq,
            ffn_world_rank=ffn_world_rank,
            layer_idx=layer_idx,
            tokens=tokens,
            group_list=group_list,
            total_time=self.events[0].elapsed_time(self.events[-1]),
        )

    def to_stage_record(self, ffn_world_rank: int) -> StageRecord:
        return StageRecord(
            seq=self.seq,
            ffn_world_rank=ffn_world_rank,
            recv_ms=self.events[0].elapsed_time(self.events[1]),
            w13_ms=self.events[1].elapsed_time(self.events[2]),
            w2_ms=self.events[2].elapsed_time(self.events[3]),
            send_ms=self.events[3].elapsed_time(self.events[4]),
        )


class BackgroundWriter(Protocol):
    def write_batch(
        self,
        tx_batch: list[TxRecord],
        stage_batch: list[StageRecord],
    ) -> None: ...

    def close(self) -> None: ...


class FFNProfileRecorder:
    META_NUM = 4  # [tokens, src_rank, layer_idx, attn_seq]

    def __init__(
        self,
        capacity: int,
        topology: AFDAsyncTopology,
        mode: WorkerMode,
        writer: BackgroundWriter | None = None,
    ) -> None:
        self.capacity = capacity
        # Pre-allocate two pools in pinned memory for the ring buffer:
        # meta: [token, src_rank, layer_idx]
        # group: group list in fused moe
        self.meta_pool = torch.zeros(
            (capacity, self.META_NUM),
            pin_memory=True,
            dtype=torch.int64,
        )
        self.group_pool = torch.zeros(
            (capacity, topology.expert_per_rank),
            pin_memory=True,
            dtype=torch.int64,
        )

        self.pending: deque[ProfileSlot] = deque()
        self.free: deque[ProfileSlot] = deque(
            self.create_profile_slot(i, mode) for i in range(capacity)
        )

        # For record
        self.seq = 0
        self.mode = mode
        self.rank = topology.role_rank
        self.world_rank = topology.world_rank
        self._attn_rank_to_seq: defaultdict[int, int] = defaultdict(int)
        self.bg_writer = writer

    # Context manager wrapper
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # Methods for SPSC ring buffer
    # Acquire: get the slots for producer from the free queue
    # Submit: submit the slots of producer to the pending queue
    # Drain: let the consumer clean out all the finished slots
    def acquire(self) -> ProfileSlot:
        if not self.free:
            self.drain(force_one=True)

        slot = self.free.popleft()
        slot.seq = self.seq
        self.seq += 1

        return slot

    def submit(self, slot: ProfileSlot) -> None:
        self.pending.append(slot)

    def drain(self, force_one: bool = False, flush_all: bool = False) -> None:
        tx_batch: list[TxRecord] = []
        stage_batch: list[StageRecord] = []
        while self.pending:
            slot = self.pending[0]
            end_event = slot.events[-1]

            need_sync = flush_all or (not self.free and force_one)

            if not end_event.query():  # event not finished
                if not need_sync:
                    # Stop draining pending queue
                    break
                end_event.synchronize()

            self.pending.popleft()
            self.free.append(slot)

            is_mega = self.mode in (WorkerMode.MEGA_EAGER, WorkerMode.MEGA_GRAPH)
            if is_mega:
                attn_seq = int(slot.meta_list[-1].item())
                # Attn seq only set to 0 if mega pull is idle
                if attn_seq == 0:
                    continue
            else:
                attn_rank = int(slot.meta_list[1].item())
                self._attn_rank_to_seq[attn_rank] += 1
                # Self-incrementing id for the payload from same DP group in A-Pool
                attn_seq = self._attn_rank_to_seq[attn_rank]

            tx_batch.append(
                slot.to_tx_record(
                    mode=self.mode,
                    attn_seq=attn_seq,
                    ffn_rank=self.rank,
                    ffn_world_rank=self.world_rank,
                )
            )
            if self.mode == WorkerMode.LAYERED_EAGER:
                stage_batch.append(slot.to_stage_record(self.world_rank))

        if not tx_batch:
            # Nothing drained
            return

        if self.bg_writer is not None:
            self.bg_writer.write_batch(tx_batch=tx_batch, stage_batch=stage_batch)

    def close(self) -> None:
        self.drain(flush_all=True)
        if self.bg_writer is not None:
            self.bg_writer.close()

    def create_profile_slot(self, idx: int, mode: WorkerMode) -> ProfileSlot:
        num_events = get_num_events(mode)

        return ProfileSlot(
            events=tuple(
                torch.npu.Event(enable_timing=True) for _ in range(num_events)
            ),
            group_list=self.group_pool[idx],
            meta_list=self.meta_pool[idx],
        )

    def _copy_metadata_to_slot(
        self,
        slot: ProfileSlot,
        batch_info: torch.Tensor,
        group_list: torch.Tensor,
    ) -> None:
        # Group list
        slot.group_list.copy_(group_list, non_blocking=True)
        # Mega list
        slot.meta_list[:3].copy_(
            batch_info[:3],
            non_blocking=True,
        )  # [tokens, src_rank, layer_idx]
        if self.mode in (WorkerMode.MEGA_EAGER, WorkerMode.MEGA_GRAPH):
            # attn_seq
            slot.meta_list[3].copy_(batch_info[-1], non_blocking=True)


def get_num_events(mode: WorkerMode) -> int:
    match mode:
        case WorkerMode.LAYERED_EAGER:
            return 5  # (recv, w13, w2, send)
        case WorkerMode.LAYERED_GRAPH | WorkerMode.MEGA_EAGER | WorkerMode.MEGA_GRAPH:
            return 2  # megakernel or graph
