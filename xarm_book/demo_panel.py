"""Button panel of the presentation demo, shown inside the Isaac Sim window. Import after the simulator has started."""

import omni.ui as ui
import omni.usd

from demo_content import BOOKS, CATEGORIES, LAYOUTS
from demo_controller import RUNNING
from demo_scene import CAMERAS

# Colors are 0xAABBGGRR.
PLAIN, SELECTED, GO, STOP = 0xFF3C3C3C, 0xFFB56A1E, 0xFF2F8A32, 0xFF3030A8
SPEEDS = (1.0, 1.5, 2.0)
VIEWS = {"Main": ((-0.15, -1.35, 1.10), (0.42, -0.30, 0.08), 15.5), "Scene (ZED)": CAMERAS["scene_zed"],
         "Task (HIK)": CAMERAS["task_hik"], "Label (HIK)": CAMERAS["label_hik"]}


class DemoPanel:
    def __init__(self, controller):
        self.controller = controller
        self.speed = 1.0
        self.view = "Main"
        self._layout_buttons, self._book_buttons, self._speed_buttons, self._view_buttons = {}, {}, {}, {}
        self.title = "Book Sorting Demo"
        self._window = ui.Window(self.title, width=430, height=660)
        with self._window.frame:
            with ui.VStack(spacing=6, height=0):
                self._heading("1. Name tag layout (left | center | right)")
                with ui.HStack(spacing=4, height=34):
                    for name in LAYOUTS:
                        self._layout_buttons[name] = ui.Button(name, clicked_fn=lambda n=name: controller.select_layout(n))
                self._order = ui.Label("", height=20)
                self._heading("2. Book")
                with ui.VStack(spacing=4):
                    for category, book in BOOKS.items():
                        self._book_buttons[category] = ui.Button(
                            f"{book['title']}  ({CATEGORIES[category]})", height=30,
                            clicked_fn=lambda c=category: controller.select_book(c))
                self._heading("3. Run")
                with ui.HStack(spacing=4, height=44):
                    self._start = ui.Button("START", clicked_fn=controller.start, style={"background_color": GO})
                    ui.Button("RESET", clicked_fn=controller.reset, style={"background_color": STOP})
                with ui.HStack(spacing=4, height=28):
                    ui.Label("Speed", width=60)
                    for speed in SPEEDS:
                        self._speed_buttons[speed] = ui.Button(f"{speed:g}x", clicked_fn=lambda s=speed: self._set_speed(s))
                self._heading("Status")
                self._decision = ui.Label("", height=20, word_wrap=True)
                self._note = ui.Label("(category from a fixed table in the simulation, no VLM)", height=18)
                self._stage = ui.Label("", height=20)
                self._result = ui.Label("", height=20)
                self._heading("View")
                with ui.HStack(spacing=4, height=28):
                    for name in VIEWS:
                        self._view_buttons[name] = ui.Button(name, clicked_fn=lambda n=name: self.set_view(n))
        self.set_view("Main")
        self.update()

    def move_to(self, x, y):
        """Place the panel at a position in the app window, in pixels."""
        self._window.position_x = x
        self._window.position_y = y

    @staticmethod
    def _heading(text):
        ui.Spacer(height=4)
        ui.Label(text, height=20, style={"color": 0xFFD0D0D0, "font_size": 16})

    def _set_speed(self, speed):
        self.speed = speed

    def set_view(self, name):
        """Move the viewport camera to the main view or to one of the three cameras of the real setup."""
        eye, target, focal = VIEWS[name]
        self.controller.env.sim.set_camera_view(eye, target)
        camera = omni.usd.get_context().get_stage().GetPrimAtPath("/OmniverseKit_Persp")
        if camera.IsValid():
            camera.GetAttribute("focalLength").Set(focal)
        self.view = name

    def update(self):
        """Show the controller's current state. Called once per control step."""
        # A click in the viewport selects an object and draws move handles on it. Dropping the selection hides them.
        selection = omni.usd.get_context().get_selection()
        if selection.get_selected_prim_paths():
            selection.clear_selected_prim_paths()
        c = self.controller
        running = c.state == RUNNING
        for buttons, current in ((self._layout_buttons, c.layout), (self._book_buttons, c.book),
                                 (self._speed_buttons, self.speed), (self._view_buttons, self.view)):
            for key, button in buttons.items():
                button.style = {"background_color": SELECTED if key == current else PLAIN}
        for button in (*self._layout_buttons.values(), *self._book_buttons.values(), self._start):
            button.enabled = not running
        self._order.text = f"{c.layout}:  {c.layout_order}"
        self._decision.text = c.decision
        self._stage.text = f"State: {c.state}" + (f"  /  {c.stage}" if c.stage else "")
        self._result.text = c.result
