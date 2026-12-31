"""Per-browser ownership of datasets, completed runs, and conversation state."""
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from uuid import uuid4

import pandas as pd


@dataclass
class Run:
    root: Path
    id: str = field(default_factory=lambda: uuid4().hex)
    sequence: int = 0
    archive: str | None = None
    map_html: str = ""
    figures: list = field(default_factory=list)
    science: dict = field(default_factory=dict)
    estimator: str | None = None
    followup: tuple[str, dict] | None = None


@dataclass
class Dataset:
    path: Path
    frame: pd.DataFrame
    preview: str
    id: str = field(default_factory=lambda: uuid4().hex)
    runs: dict[str, Run] = field(default_factory=dict)
    sequence: int = 0
    current_run: str | None = None
    publication: Run | None = None
    retired: bool = False

    @property
    def result(self):
        return self.runs.get(self.current_run)


@dataclass
class PendingUpload:
    ticket: int
    source: Path
    frame: pd.DataFrame


@dataclass
class Workspace:
    lock: RLock = field(default_factory=RLock)
    datasets: dict[str, Dataset] = field(default_factory=dict)
    active: Dataset | None = None
    pending: PendingUpload | None = None
    upload_ticket: int = 0
    activation: int = 0
    conversation: int = 0
    conversation_turn: int = 0
    next_tab: tuple[str, bool] | None = None
    files_signature: tuple | None = None
    expired: bool = False
    running: int = 0

    def activate(self, dataset: Dataset | None):
        self.active = dataset
        self.activation += 1
        self.next_tab = None

    def begin_turn(self, generation):
        with self.lock:
            if self.expired or (generation is not None and generation != self.conversation):
                return None
            self.conversation_turn += 1
            self.next_tab = None
            return self.conversation_turn

    def is_current_turn(self, generation, turn):
        return not self.expired and turn is not None and self.conversation == generation and self.conversation_turn == turn

    def begin_upload(self):
        with self.lock:
            self.upload_ticket += 1
            old_pending = self.pending
            self.pending = None
            if old_pending:
                old_pending.source.unlink(missing_ok=True)
            return self.upload_ticket
