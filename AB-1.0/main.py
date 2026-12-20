import json
import os
import sys
import threading
import time
import traceback

from PySide6.QtCore import QFile, QIODevice, QMargins, QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QColor, QFont, QFontDatabase, QIcon, QKeySequence, QPalette
from PySide6.QtPdf import QPdfDocument
from PySide6.QtPdfWidgets import QPdfView
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEngineScript
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

import settings
from settings import FACTORY_PARAMS, INPUTS, START_MODE


HERE = os.path.dirname(os.path.abspath(__file__))
HTML_FILE = os.path.join(HERE, "index.html")
ICON_FILE = os.path.join(HERE, "assets", "alethrabrain_icon.svg")
README_PDF = os.path.join(HERE, "assets", "AB-1.0_Read-Me.pdf")
FONT_FILE = os.path.join(HERE, "assets", "fonts", "Figtree-Variable.ttf")
NAVY = "#0c133f"

# Menu bar and menus in the colors of the dashboard
MENU_STYLE = """
QMenuBar { background: #0a1035; color: #a4acd4; border-bottom: 1px solid #1f2a60; padding: 2px 8px; }
QMenuBar::item { padding: 4px 10px; border-radius: 6px; background: transparent; }
QMenuBar::item:selected { background: #1d2862; color: #f2f4ff; }
QMenuBar::item:pressed { background: #1d2862; color: #0afebc; }
QMenu { background: #111a4b; color: #f2f4ff; border: 1px solid #2c3874; border-radius: 8px; padding: 4px; }
QMenu::item { padding: 6px 22px 6px 14px; border-radius: 6px; }
QMenu::item:selected { background: rgba(10, 254, 188, 0.14); color: #0afebc; }
"""
SCROLLBAR_STYLE = """
QScrollBar:vertical, QScrollBar:horizontal { background: #0c133f; border: none; margin: 0; }
QScrollBar:vertical { width: 12px; }
QScrollBar:horizontal { height: 12px; }
QScrollBar::handle { background: #2c3874; border-radius: 4px; margin: 3px; min-height: 40px; min-width: 40px; }
QScrollBar::handle:hover { background: #3a4785; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
"""


def no_report(key:str, detail:str = "", seconds:float = 0.0):
    pass


def no_info(text:str):
    pass


def model_results(retrain:bool = False, refresh:bool = False, report=no_report):
    """Loads the trained AlethraBrain models, or trains them (PyTorch) if missing, outdated or forced."""
    import optimize

    import alethra_model as am
    from market_data import SOURCE

    results = None if (retrain or refresh) else optimize.load()
    # Retrain when the cached models were made for other inputs, another data source or an older network
    outdated = results is None or results.get("inputs") != INPUTS or results.get("source") != SOURCE \
        or results.get("features") != am.FEATURES or "scaleWindow" not in results or results.get("fee") != am.FEE
    if outdated:
        print("Training AlethraBrain (Binance history in-sample, Hyperliquid after), this takes about 5-10 minutes...")
        report("training")
        results = optimize.run_optimization(INPUTS, refresh=refresh)
        optimize.save(results)
    # Up to the latest finished daily candle (the trained models end on the day they were made)
    return optimize.extend_to_latest(INPUTS, results)


def build_config(retrain:bool = False, refresh:bool = False, report=no_report, info=no_info):
    """Trained models and analysis data for the page (window.NETWORK_CONFIG).
    For the loading screen: report(step key, detail, seconds) before every step (texts and tips: loading.js),
    info(text) for the line at the bottom."""
    report("tools")
    import optimize
    from brain_data import compute_display_data
    from market_data import CASH_SYMBOL

    report("models")
    results = model_results(retrain, refresh, report)
    coins = [symbol for symbol in INPUTS if symbol != CASH_SYMBOL]
    info(f"Prices up to {results['dates'][-1]} · {len(coins)} coins · daily candles from Binance and Hyperliquid")
    report("market")
    frame = optimize.hybrid_frame(INPUTS, results)         # same prices and last day as the trained models
    report("assets", " · ".join(coins))
    display = {str(lookback): compute_display_data(frame, lookback) for lookback in results["lookbacks"]}
    report("simulator")
    simulator = optimize.simulator_data(INPUTS, results)
    return {"input": INPUTS, "standard": settings.STANDARD_PARAMS, "factory": FACTORY_PARAMS,
            "saved": sorted(settings.saved_params()), "startMode": START_MODE,
            "data": {"display": display, "model": results, "simulator": simulator}}


def config_script(config:dict = None, retrain:bool = False, refresh:bool = False):
    # Makes the trained models and the analysis data available to the page as window.NETWORK_CONFIG
    if config is None:
        config = build_config(retrain, refresh)
    script = QWebEngineScript()
    script.setName("network-config")
    script.setSourceCode(f"window.NETWORK_CONFIG = {json.dumps(config)};")
    script.setInjectionPoint(QWebEngineScript.DocumentCreation)
    script.setWorldId(QWebEngineScript.MainWorld)
    return script


class Loader(QObject):
    """Prepares the config in a background thread; the signals arrive in the window's (main) thread."""
    progress = Signal(str, str, float)
    info = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def start(self, retrain:bool, refresh:bool):
        threading.Thread(target=self.run, args=(retrain, refresh), daemon=True).start()

    def report(self, key:str, detail:str = "", seconds:float = 0.0):
        self.progress.emit(key, detail, seconds)

    def run(self, retrain:bool, refresh:bool):
        try:
            self.finished.emit(build_config(retrain, refresh, self.report, self.info.emit))
        except Exception as error:
            traceback.print_exc()
            self.failed.emit(f"{type(error).__name__}: {error}")


class SettingsBridge(QObject):
    """Lets the page save the inputs of a strategy as its new standard (settings.save_params -> user_settings.json),
    so nobody has to edit settings.py. The page calls it through QWebChannel (window.settingsBridge)."""

    @Slot(str, str, result=str)
    def save(self, mode:str, params:str):
        try:
            settings.save_params(mode, json.loads(params))
            return json.dumps({"ok": True, "file": os.path.basename(settings.USER_FILE)})
        except Exception as error:
            return json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"})

    @Slot(str, result=str)
    def reset(self, mode:str):
        try:
            return json.dumps({"ok": True, "params": settings.save_params(mode, None)})
        except Exception as error:
            return json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"})


class HyperliquidBridge(QObject):
    """The Hyperliquid window and "Rebalance now" (hyperliquid_link). Every request runs in a background thread, so the
    window stays responsive while Hyperliquid answers; the answer comes back through the done signal.
    The private key goes from the page to Python once (Connect) and is never sent back to the page."""
    done = Signal(str, str)
    PLAN_LIFETIME = 180           # seconds a reviewed plan may be executed

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plan = None          # (time, plan) of the last plan shown to the user

    @Slot(str, str, str)
    def request(self, request_id:str, method:str, payload:str):
        threading.Thread(target=self.run, args=(request_id, method, json.loads(payload or "{}")), daemon=True).start()

    def run(self, request_id:str, method:str, payload:dict):
        try:
            answer = {"ok": True, **getattr(self, f"do_{method}")(payload)}
        except ValueError as error:
            answer = {"ok": False, "error": str(error)}
        except Exception as error:
            traceback.print_exc()
            answer = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        self.done.emit(request_id, json.dumps(answer, default=float))

    def status(self, settings:dict = None) -> dict:
        import hyperliquid_link as hl
        settings = settings or hl.read_settings()
        return {"settings": hl.public_settings(settings), "schedule": hl.schedule(settings)}

    def do_status(self, payload:dict):
        return self.status()

    def do_snapshot(self, payload:dict):
        import hyperliquid_link as hl
        settings = hl.read_settings()
        if not hl.is_connected(settings):
            return {**self.status(settings), "snapshot": None}
        return {**self.status(settings), "snapshot": hl.snapshot(settings)}

    def credentials(self, payload:dict):
        """Network, account and key of the window; an empty key field keeps the saved key (same network only)."""
        import hyperliquid_link as hl
        saved = hl.read_settings()
        network = payload.get("network", saved["network"])
        account = (payload.get("account") or "").strip() or saved["account"]
        key = (payload.get("key") or "").strip()
        if not key:
            if network != saved["network"] or account.lower() != saved["account"].lower() or not saved["key"]:
                raise ValueError("Enter the private key of the API wallet (API wallets are per network and account).")
            key = saved["key"]
        return network, account, key

    def do_test(self, payload:dict):
        import hyperliquid_link as hl
        return {"check": hl.check_connection(*self.credentials(payload))}

    def do_connect(self, payload:dict):
        import hyperliquid_link as hl
        network, account, key = self.credentials(payload)
        check = hl.check_connection(network, account, key)
        mode = payload.get("mode", "long_only")
        share = min(1.0, max(0.0, float(payload.get("share", 1.0))))
        hl.write_settings({"HL_NETWORK": network, "HL_ACCOUNT_ADDRESS": account,
                           "HL_API_PRIVATE_KEY": key if key.startswith("0x") else f"0x{key}",
                           "AB1_MODE": mode if mode in ("long_only", "long_short") else "long_only",
                           "AB1_CAPITAL_SHARE": f"{share:g}"})
        self.plan = None
        return {"check": check, **self.status()}

    def do_update(self, payload:dict):
        """Strategy and managed share of an existing connection (no key needed)."""
        import hyperliquid_link as hl
        updates = {}
        if payload.get("mode") in ("long_only", "long_short"):
            updates["AB1_MODE"] = payload["mode"]
        if "share" in payload:
            updates["AB1_CAPITAL_SHARE"] = f"{min(1.0, max(0.0, float(payload['share']))):g}"
        hl.write_settings(updates)
        self.plan = None
        return self.status()

    def do_disconnect(self, payload:dict):
        import hyperliquid_link as hl
        hl.write_settings({"HL_API_PRIVATE_KEY": None})
        self.plan = None
        return self.status()

    def do_plan(self, payload:dict):
        import hyperliquid_link as hl
        settings = hl.read_settings()
        if not hl.is_connected(settings):
            raise ValueError("Not connected: connect your Hyperliquid account first.")
        plan = hl.rebalance_plan(settings)
        self.plan = (time.time(), plan)
        return {"plan": plan, **self.status(settings)}

    def do_execute(self, payload:dict):
        import hyperliquid_link as hl
        if self.plan is None or time.time() - self.plan[0] > self.PLAN_LIFETIME:
            raise ValueError("The plan is older than 3 minutes. Review it again before sending orders.")
        settings = hl.read_settings()
        plan = self.plan[1]
        self.plan = None
        if plan["network"] != settings["network"] or plan["mode"] != settings["mode"]:
            raise ValueError("The connection changed since the plan was made. Review it again.")
        results = hl.execute_plan(settings, plan)
        return {"results": results, **self.status(settings), "snapshot": hl.snapshot(settings)}


def bridge_scripts():
    """Qt's qwebchannel.js and a small script that connects window.settingsBridge once the page starts."""
    file = QFile(":/qtwebchannel/qwebchannel.js")
    file.open(QIODevice.OpenModeFlag.ReadOnly)
    library = bytes(file.readAll()).decode("utf-8")
    connect = """
        window.settingsBridge = new Promise((resolve) => {
            if (!window.qt || !qt.webChannelTransport) { resolve(null); return; }
            new QWebChannel(qt.webChannelTransport, (channel) => {
                window.hyperliquidBridgeObject = channel.objects.hyperliquid;
                resolve(channel.objects.settings);
            });
        });"""
    scripts = []
    for name, source in (("qwebchannel", library), ("settings-bridge", connect)):
        script = QWebEngineScript()
        script.setName(name)
        script.setSourceCode(source)
        script.setInjectionPoint(QWebEngineScript.DocumentCreation)
        script.setWorldId(QWebEngineScript.MainWorld)
        scripts.append(script)
    return scripts


class HelpWindow(QMainWindow):
    """The Read-Me as a PDF (assets/AB-1.0_Read-Me.pdf), shown inside the app."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AlethraBrain · Read-Me")
        self.setWindowIcon(QIcon(ICON_FILE))
        self.resize(940, 1000)
        self.document = QPdfDocument(self)
        self.document.load(README_PDF)
        view = QPdfView(self)
        view.setDocument(self.document)
        view.setPageMode(QPdfView.PageMode.MultiPage)
        view.setZoomMode(QPdfView.ZoomMode.FitToWidth)
        view.setPageSpacing(14)
        view.setDocumentMargins(QMargins(28, 24, 28, 24))
        palette = view.palette()
        palette.setColor(QPalette.ColorRole.Dark, QColor(NAVY))      # background around the pages
        view.setPalette(palette)
        view.setStyleSheet(f"QPdfView {{ background: {NAVY}; border: none; }}" + SCROLLBAR_STYLE)
        self.setCentralWidget(view)


class NetworkWindow(QMainWindow):

    def __init__(self, retrain:bool = False, refresh:bool = False):
        super().__init__()
        self.setWindowTitle("AlethraBrain · Market data")
        self.setWindowIcon(QIcon(ICON_FILE))
        self.resize(1400, 860)
        self.help_window = None
        self.closing = False            # closing animation running
        self.closed = False             # animation done: the window may really close
        self.build_menu()

        # The dashboard page opens at once under its loading screen; the data is prepared in the background
        # and handed over when it is ready (no second page load, so the loading animation runs without a break)
        self.view = QWebEngineView()
        self.view.page().setBackgroundColor(QColor("#0c133f"))
        # "Save" / "Factory" in the Inputs panel write the standard inputs through this bridge
        self.bridge = SettingsBridge(self)
        self.channel = QWebChannel(self)
        self.channel.registerObject("settings", self.bridge)
        self.hyperliquid = HyperliquidBridge(self)
        self.channel.registerObject("hyperliquid", self.hyperliquid)
        self.view.page().setWebChannel(self.channel)
        for script in bridge_scripts():
            self.view.page().scripts().insert(script)
        self.view.loadFinished.connect(self.on_page_loaded)
        self.view.load(QUrl.fromLocalFile(HTML_FILE))
        self.setCentralWidget(self.view)

        self.page_ready = False
        self.progress = None          # last step (key, detail, seconds), info line, data, error
        self.info_text = None
        self.config = None
        self.failure = None
        self.loader = Loader()
        self.loader.progress.connect(self.on_progress)
        self.loader.info.connect(self.on_info)
        self.loader.finished.connect(self.on_finished)
        self.loader.failed.connect(self.on_failed)
        self.loader.start(retrain, refresh)

    def js(self, code:str):
        if self.page_ready:
            self.view.page().runJavaScript(code)

    def on_page_loaded(self, ok:bool):
        # Anything reported before the page was ready is sent now
        self.page_ready = True
        if self.info_text is not None:
            self.on_info(self.info_text)
        if self.progress is not None:
            self.on_progress(*self.progress)
        if self.failure is not None:
            self.on_failed(self.failure)
        elif self.config is not None:
            self.on_finished(self.config)

    def on_progress(self, key:str, detail:str, seconds:float):
        self.progress = (key, detail, seconds)
        self.js(f"loading.step({json.dumps(key)}, {json.dumps(detail)}, {seconds})")

    def on_info(self, text:str):
        self.info_text = text
        self.js(f"loading.info({json.dumps(text)})")

    def on_finished(self, config:dict):
        self.config = config
        self.js(f"window.NETWORK_CONFIG = {json.dumps(config)}; loading.boot();")

    def on_failed(self, message:str):
        self.failure = message
        self.js(f"loading.fail({json.dumps(message)})")

    # --- menu bar: Help (the Read-Me as PDF) and Exit --------------------------------------------------

    def build_menu(self):
        bar = self.menuBar()
        bar.setStyleSheet(MENU_STYLE)
        families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(FONT_FILE))
        if families:
            font = QFont(families[0])
            font.setPixelSize(13)
            bar.setFont(font)
        help_menu = bar.addMenu("Help")
        readme = QAction("Read-Me (PDF)", self)
        readme.setShortcut(QKeySequence("F1"))
        readme.triggered.connect(self.show_help)
        help_menu.addAction(readme)
        exit_action = QAction("Exit", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)
        bar.addAction(exit_action)

    def show_help(self):
        if not os.path.exists(README_PDF):
            QMessageBox.warning(self, "AlethraBrain", f"The Read-Me is missing:\n{README_PDF}")
            return
        if self.help_window is None:
            self.help_window = HelpWindow()
        self.help_window.show()
        self.help_window.raise_()
        self.help_window.activateWindow()

    # --- closing: the opening animation in reverse, then the window closes ------------------------------

    def closeEvent(self, event):
        if self.closed:
            if self.help_window is not None:
                self.help_window.close()
            event.accept()
            return
        event.ignore()
        if self.closing:
            return
        self.closing = True
        if not self.page_ready:
            self.finish_close()
            return
        self.view.page().runJavaScript("window.loading ? loading.close() : 0", 0, self.on_close_started)
        QTimer.singleShot(5000, self.finish_close)          # in case the page does not answer

    def on_close_started(self, duration):
        QTimer.singleShot(int(duration or 0), self.finish_close)

    def finish_close(self):
        if self.closed:
            return
        self.closed = True
        self.close()


def restore_snap_environment():
    # Linux only (no effect elsewhere): the VS Code snap breaks Qt's GTK theme on newer GNOME
    suffix = "_VSCODE_SNAP_ORIG"
    for key in [k for k in os.environ if k.endswith(suffix)]:
        variable = key[:-len(suffix)]
        original = os.environ[key]
        if original:
            os.environ[variable] = original
        else:
            os.environ.pop(variable, None)


def windows_taskbar_identity():
    """Windows groups windows by the program: without its own ID the taskbar shows Python's icon, not AlethraBrain's."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AlethraBrain.AB-1.0")
        except (AttributeError, OSError):
            pass


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):          # Windows consoles: never crash on "·" in the output
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    restore_snap_environment()
    windows_taskbar_identity()
    app = QApplication(sys.argv)
    app.setApplicationName("AlethraBrain")
    app.setDesktopFileName("alethrabrain")       # Wayland: the dock takes the icon of alethrabrain.desktop
    app.setWindowIcon(QIcon(ICON_FILE))
    window = NetworkWindow(retrain="--retrain" in sys.argv, refresh="--refresh" in sys.argv)
    window.show()
    sys.exit(app.exec())
