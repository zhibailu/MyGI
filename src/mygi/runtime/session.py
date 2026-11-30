"""Windows composition is lazy: offline planning and replay never acquire input."""
from mygi.config import Settings
from mygi.perception.localization import SurfacePosition
from mygi.perception.vision import MinimapVision
from mygi.perception.state import visual_provider
from .observations import ObservationStream
from mygi.records import RunRecord


class GameSession:
    def __init__(self, settings: Settings, record: RunRecord, cancelled, *, control=False, state_factory=visual_provider):
        from mygi.adapters.windows.capture import grab
        import os
        from mygi.adapters.windows.window import enable_dpi_awareness, find_game, check_cancel, process_elevated
        enable_dpi_awareness()
        self.game = find_game()
        if process_elevated(self.game.pid) and not process_elevated(os.getpid()):
            raise RuntimeError("游戏以管理员权限运行，MyGI 当前为普通权限。请从管理员权限的 VS Code 启动 MyGI；本次未取得游戏画面，也未发送输入。")
        self.cancelled, self.check_cancel, self.control = cancelled, check_cancel, control
        self.settings, self.record = settings, record
        self.keyboard = self.mouse = None
        self.observations = ObservationStream(lambda: grab(self.game), state_factory(settings), record)
        try:
            if control:
                from mygi.adapters.windows.keyboard import BackgroundKeyboard
                from mygi.adapters.windows.mouse import ForegroundMouse
                self.keyboard = BackgroundKeyboard(self.game)
                self.mouse = ForegroundMouse(self.game)
        except BaseException:
            self.close()
            raise

    def map_travel(self, capture):
        # Map UI has its own image adapters; it never borrows state-provider internals.
        from mygi.control.teleport import MapTravel
        from mygi.perception.ocr import ReceiptOCR
        vision = MinimapVision(self.settings.resources / 'vision/paimon.png')
        return MapTravel(self.game,self.keyboard,self.mouse,vision,
                         SurfacePosition(self.settings.map_features,vision),
                         ReceiptOCR(self.settings.ocr_assets),self.settings.map_features,
                         self.record.path,self.guard,self.record.event,capture=capture)

    def start(self):
        self.observations.start()

    def acquire_control(self):
        self.cancelled()
        self.game.wake_foreground()
        self.guard()

    def guard(self):
        self.cancelled()
        self.record.check()
        self.check_cancel()
        self.game.require_renderable()
        self.observations.check()
        # Capture and message-based keyboard input support background execution.
        # Mouse primitives own foreground acquisition immediately before input.

    def close(self):
        errors = []
        if self.keyboard:
            try:
                self.keyboard.release_all()
            except Exception as error:
                errors.append(f"Input release: {error}")
        try:
            self.observations.close()
        except Exception as error:
            errors.append(f"Observation shutdown: {error}")
        if errors:
            raise RuntimeError("; ".join(errors))
