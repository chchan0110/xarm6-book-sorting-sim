"""State of the presentation demo: which layout and book are selected, and whether a run is in progress.

The button panel calls the methods here, and the main loop calls tick() once per control step. Import after the
simulator has started.
"""

import torch

from isaaclab.utils.math import matrix_from_quat

from demo_content import BOOKS, CATEGORIES, LAYOUTS
from demo_env import set_book, set_layout, target_slot
from demo_motion import book_in_slot, fk, motion
from xarm_book_env.env_cfg import HOME_Q

READY, RUNNING, FINISHED = "ready", "running", "finished"


class DemoController:
    def __init__(self, env, layout="P1", book="humanities"):
        self.env = env
        self.layout = layout
        self.book = book
        self.state = READY
        self.stage = ""
        self.result = ""
        self._run = None
        self._slot = None
        self._obs = None
        pos, quat = fk(HOME_Q, env.device)
        self._home = torch.cat((pos, quat.view(-1), torch.zeros(1, device=env.device))).unsqueeze(0)
        self._action = self._home
        set_layout(layout)
        set_book(book)
        self._reset_scene()

    @property
    def decision(self):
        """How the target holder follows from the book and the layout. The category comes from a fixed table."""
        slot = target_slot(self.layout, self.book)
        return f"{BOOKS[self.book]['title']} -> {CATEGORIES[self.book]} -> {self.layout} -> {slot} holder"

    @property
    def layout_order(self):
        return "  |  ".join(CATEGORIES[c] for c in LAYOUTS[self.layout])

    def _reset_scene(self):
        self._obs, _ = self.env.reset()
        self._action = self._home
        self._run = None
        self.state = READY
        self.stage = ""
        self.result = ""

    def select_layout(self, layout):
        if self.state == RUNNING:
            return
        # After a finished run the book sits in a holder, so the scene goes back to its start first.
        if self.state == FINISHED:
            self._reset_scene()
        self.layout = layout
        set_layout(layout)

    def select_book(self, book):
        if self.state == RUNNING:
            return
        if self.state == FINISHED:
            self._reset_scene()
        self.book = book
        set_book(book)

    def start(self):
        if self.state == RUNNING:
            return
        self._reset_scene()
        self._slot = target_slot(self.layout, self.book)
        self._run = motion(self._slot, self.env.step_dt, self.env.device,
                           lambda: self._obs["policy"]["joint_pos"][0, :6].tolist())
        self.state = RUNNING

    def reset(self):
        """Back to the start: robot in its waiting pose, book on the desk. Also stops a run in progress."""
        self._reset_scene()

    def tick(self):
        """Advance the simulation by one control step."""
        if self.state == RUNNING:
            try:
                self.stage, pos, quat, grip = next(self._run)
                self._action = torch.cat((pos, quat.view(-1), torch.tensor([grip], device=self.env.device))).unsqueeze(0)
            except StopIteration:
                policy = self._obs["policy"]
                inserted = book_in_slot(policy["book_pos"][0], matrix_from_quat(policy["book_quat"])[0], policy["eef_pos"][0], self._slot)
                self.result = f"{'Inserted into' if inserted else 'NOT inserted into'} the {self._slot} holder"
                self.state = FINISHED
                self.stage = "done"
        self._obs = self.env.step(self._action)[0]
