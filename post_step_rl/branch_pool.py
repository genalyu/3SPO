"""Restore sibling prefixes in separate CPU processes, preserving branch order."""
import atexit
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

from .alfworld import Game
from .core import restore

_worker = None


def _init():
    global _worker
    _worker = Game()
    atexit.register(_worker.close)


def step_after_restore(game, task, actions, states, choices, action):
    restore(game, task, actions, states)
    if sorted(game.state.admissible_commands) != choices:
        raise RuntimeError("Restored action set differs")
    return game.step(action)


def _run(task, actions, states, choices, action):
    return step_after_restore(_worker, task, actions, states, choices, action)


class BranchGame(Game):
    def __init__(self, workers):
        super().__init__()
        if not 1 <= workers <= 7:
            raise ValueError("expected one to seven sibling workers")
        self.workers = workers
        self.pool = None

    def siblings(self, task, node, choices, actions):
        if not actions:
            return []
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=self.workers, initializer=_init,
                                            mp_context=multiprocessing.get_context("spawn"))
        return [self.pool.submit(_run, task, node.actions, node.states, choices, a) for a in actions]

    def shutdown(self):
        # Game.reset also calls close on task changes, so keep pool lifetime separate.
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
