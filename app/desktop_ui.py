"""PySide6 desktop interface for Avatar Copilot."""

from __future__ import annotations

import asyncio
import logging
import shutil
import threading
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.audio.capture import list_input_devices
from app.config import Settings
from app.events import CopilotEvent
from app.pipeline import CopilotPipeline

logger = logging.getLogger(__name__)

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif;
    font-size: 13px;
}
QFrame#Card {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 14px;
}
QLabel#Title {
    font-size: 18px;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: 0.6px;
}
QLabel#SectionLabel {
    font-size: 11px;
    font-weight: 700;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
QLabel#Badge {
    background-color: #1e293b;
    color: #38bdf8;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#BadgeGreen {
    background-color: #064e3b;
    color: #6ee7b7;
    border: 1px solid #047857;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 9px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #334155;
}
QPushButton#Primary {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton#Primary:hover {
    background-color: #0369a1;
}
QPushButton#Danger {
    background-color: #7f1d1d;
    border-color: #dc2626;
    color: #fee2e2;
}
QPushButton#Danger:hover {
    background-color: #991b1b;
}
QLineEdit, QTextEdit, QComboBox, QListWidget {
    background-color: #0f172a;
    color: #f1f5f9;
    border: 1px solid #1e293b;
    border-radius: 9px;
    padding: 7px;
}
QLineEdit:focus, QTextEdit:focus {
    border-color: #38bdf8;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    border-radius: 10px;
    background-color: #111827;
}
QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    padding: 7px 14px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #f8fafc;
    font-weight: 600;
}
QCheckBox {
    color: #cbd5e1;
    spacing: 6px;
}
"""


def _pil_to_qpixmap(img: Image.Image) -> QPixmap:
    rgb = img.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class PipelineBridge(QObject):
    """Bridges background asyncio pipeline events onto the Qt main thread."""

    event_received = Signal(object)

    def __init__(self, pipeline: CopilotPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self.pipeline.bind_loop(self._loop)
        self.pipeline.add_listener(self._on_event)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _on_event(self, event: CopilotEvent) -> None:
        self.event_received.emit(event)

    def submit(self, coro) -> None:
        asyncio.run_coroutine_threadsafe(coro, self._loop)

    def shutdown(self) -> None:
        self.pipeline.remove_listener(self._on_event)
        try:
            self.pipeline.stop_listening()
        except Exception:
            pass
        fut = asyncio.run_coroutine_threadsafe(self.pipeline.interrupt(), self._loop)
        try:
            fut.result(timeout=1.5)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=1.5)


class AvatarCopilotWindow(QMainWindow):
    """Main desktop interface for Avatar Copilot."""

    def __init__(self, pipeline: CopilotPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.bridge = PipelineBridge(pipeline)
        self.bridge.event_received.connect(self._handle_event)

        self.setWindowTitle("AVATAR COPILOT — Local AI Digital Human")
        self.resize(1180, 760)
        self.setStyleSheet(DARK_STYLESHEET)

        self._build_ui()
        self._refresh_devices()
        self._refresh_knowledge()
        self._refresh_history()
        self._update_status_badges()

        # 30 FPS avatar preview timer
        self._avatar_timer = QTimer(self)
        self._avatar_timer.timeout.connect(self._render_avatar_frame)
        self._avatar_timer.start(33)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(12)

        # Header bar
        header = QFrame()
        header.setObjectName("Card")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 10, 16, 10)

        title = QLabel("AVATAR COPILOT")
        title.setObjectName("Title")
        h_layout.addWidget(title)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Practice Mode", "practice")
        self.mode_combo.addItem("Disclosed Live Mode", "disclosed_live")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        h_layout.addWidget(self.mode_combo)

        self.consent_checkbox = QCheckBox("Participants notified & consent confirmed")
        self.consent_checkbox.setChecked(self.pipeline.consent_acknowledged)
        self.consent_checkbox.toggled.connect(self._on_consent_toggled)
        h_layout.addWidget(self.consent_checkbox)

        h_layout.addStretch(1)

        self.audio_status_badge = QLabel("Audio: Standby")
        self.audio_status_badge.setObjectName("Badge")
        h_layout.addWidget(self.audio_status_badge)

        self.backend_badge = QLabel("Initializing...")
        self.backend_badge.setObjectName("Badge")
        h_layout.addWidget(self.backend_badge)

        main_layout.addWidget(header)

        # Main splitter: Avatar Stage (left) | Q&A + Tabs (right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left column — Avatar stage + audio controls
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(16, 14, 16, 14)
        left_layout.setSpacing(10)

        stage_label = QLabel("YOUR AI DIGITAL HUMAN")
        stage_label.setObjectName("SectionLabel")
        left_layout.addWidget(stage_label)

        self.avatar_label = QLabel()
        self.avatar_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.avatar_label.setMinimumSize(380, 380)
        self.avatar_label.setStyleSheet("background-color: #0d121e; border-radius: 14px;")
        left_layout.addWidget(self.avatar_label, stretch=1)

        portrait_row = QHBoxLayout()
        load_portrait_btn = QPushButton("Load Portrait Photo")
        load_portrait_btn.clicked.connect(self._on_load_portrait)
        portrait_row.addWidget(load_portrait_btn)

        refresh_dev_btn = QPushButton("Refresh Audio")
        refresh_dev_btn.clicked.connect(self._refresh_devices)
        portrait_row.addWidget(refresh_dev_btn)
        left_layout.addLayout(portrait_row)

        src_label = QLabel("MEETING AUDIO SOURCE")
        src_label.setObjectName("SectionLabel")
        left_layout.addWidget(src_label)

        self.device_combo = QComboBox()
        left_layout.addWidget(self.device_combo)

        capture_row = QHBoxLayout()
        self.listen_btn = QPushButton("Start Listening")
        self.listen_btn.setObjectName("Primary")
        self.listen_btn.clicked.connect(self._toggle_listening)
        capture_row.addWidget(self.listen_btn)

        self.interrupt_btn = QPushButton("Stop / Interrupt")
        self.interrupt_btn.setObjectName("Danger")
        self.interrupt_btn.clicked.connect(self._on_interrupt)
        capture_row.addWidget(self.interrupt_btn)
        left_layout.addLayout(capture_row)

        splitter.addWidget(left_card)

        # Right column — tabs (Live Q&A, History, Knowledge Base)
        right_tabs = QTabWidget()

        # Tab 1: Live Copilot
        live_tab = QWidget()
        live_layout = QVBoxLayout(live_tab)
        live_layout.setContentsMargins(14, 14, 14, 14)
        live_layout.setSpacing(10)

        q_label = QLabel("DETECTED QUESTION")
        q_label.setObjectName("SectionLabel")
        live_layout.addWidget(q_label)

        self.question_display = QTextEdit()
        self.question_display.setReadOnly(True)
        self.question_display.setMaximumHeight(92)
        self.question_display.setPlaceholderText(
            "Listening transcripts appear here, or type a practice question below..."
        )
        live_layout.addWidget(self.question_display)

        ask_row = QHBoxLayout()
        self.manual_question_input = QLineEdit()
        self.manual_question_input.setPlaceholderText(
            'Ask a test question, e.g. "Explain your ZIVANA project"'
        )
        self.manual_question_input.returnPressed.connect(self._on_ask_clicked)
        ask_row.addWidget(self.manual_question_input, stretch=1)

        self.ask_btn = QPushButton("Generate Answer")
        self.ask_btn.setObjectName("Primary")
        self.ask_btn.clicked.connect(self._on_ask_clicked)
        ask_row.addWidget(self.ask_btn)
        live_layout.addLayout(ask_row)

        a_label = QLabel("GENERATED ANSWER")
        a_label.setObjectName("SectionLabel")
        live_layout.addWidget(a_label)

        self.answer_display = QTextEdit()
        self.answer_display.setReadOnly(True)
        self.answer_display.setPlaceholderText(
            "Your grounded, spoken-style answer will stream here..."
        )
        live_layout.addWidget(self.answer_display, stretch=1)

        self.sources_label = QLabel("Sources: —")
        self.sources_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.sources_label.setWordWrap(True)
        live_layout.addWidget(self.sources_label)

        # Voice bar
        voice_card = QFrame()
        voice_card.setObjectName("Card")
        v_layout = QHBoxLayout(voice_card)
        v_layout.setContentsMargins(12, 8, 12, 8)

        self.voice_status_label = QLabel("Voice: Ready")
        self.voice_status_label.setStyleSheet("font-weight: 600; color: #38bdf8;")
        v_layout.addWidget(self.voice_status_label)

        self.speak_checkbox = QCheckBox("Speak aloud")
        self.speak_checkbox.setChecked(self.pipeline.speak_enabled)
        self.speak_checkbox.toggled.connect(self._on_speak_toggled)
        v_layout.addWidget(self.speak_checkbox)

        v_layout.addStretch(1)

        pause_btn = QPushButton("Pause")
        pause_btn.clicked.connect(self.pipeline.tts.pause)
        v_layout.addWidget(pause_btn)

        resume_btn = QPushButton("Resume")
        resume_btn.clicked.connect(self.pipeline.tts.resume)
        v_layout.addWidget(resume_btn)

        live_layout.addWidget(voice_card)
        right_tabs.addTab(live_tab, "Live Copilot")

        # Tab 2: History
        history_tab = QWidget()
        hist_layout = QVBoxLayout(history_tab)
        hist_layout.setContentsMargins(14, 14, 14, 14)
        hist_layout.setSpacing(8)

        hist_top = QHBoxLayout()
        self.history_search = QLineEdit()
        self.history_search.setPlaceholderText("Search past questions & answers...")
        self.history_search.textChanged.connect(self._refresh_history)
        hist_top.addWidget(self.history_search, stretch=1)

        del_turn_btn = QPushButton("Delete Selected")
        del_turn_btn.clicked.connect(self._on_delete_selected_turn)
        hist_top.addWidget(del_turn_btn)

        clear_btn = QPushButton("Clear All")
        clear_btn.setObjectName("Danger")
        clear_btn.clicked.connect(self._on_clear_history)
        hist_top.addWidget(clear_btn)
        hist_layout.addLayout(hist_top)

        self.history_list = QListWidget()
        self.history_list.itemSelectionChanged.connect(self._on_history_selected)
        hist_layout.addWidget(self.history_list, stretch=1)

        self.history_detail = QTextEdit()
        self.history_detail.setReadOnly(True)
        self.history_detail.setMaximumHeight(160)
        hist_layout.addWidget(self.history_detail)

        right_tabs.addTab(history_tab, "History")

        # Tab 3: Knowledge Base
        kb_tab = QWidget()
        kb_layout = QVBoxLayout(kb_tab)
        kb_layout.setContentsMargins(14, 14, 14, 14)
        kb_layout.setSpacing(8)

        kb_actions = QHBoxLayout()
        add_resume_btn = QPushButton("Add Resume File")
        add_resume_btn.setObjectName("Primary")
        add_resume_btn.clicked.connect(lambda: self._on_upload_doc("resume"))
        kb_actions.addWidget(add_resume_btn)

        add_proj_btn = QPushButton("Add Project / Notes")
        add_proj_btn.clicked.connect(lambda: self._on_upload_doc("projects"))
        kb_actions.addWidget(add_proj_btn)

        reindex_btn = QPushButton("Rebuild Index")
        reindex_btn.clicked.connect(self._on_reindex)
        kb_actions.addWidget(reindex_btn)
        kb_layout.addLayout(kb_actions)

        self.kb_info_label = QLabel("Indexed chunks: 0")
        self.kb_info_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        kb_layout.addWidget(self.kb_info_label)

        self.kb_list = QListWidget()
        kb_layout.addWidget(self.kb_list, stretch=1)

        right_tabs.addTab(kb_tab, "Knowledge Base")

        splitter.addWidget(right_tabs)
        splitter.setSizes([430, 720])
        main_layout.addWidget(splitter, stretch=1)

    def _render_avatar_frame(self) -> None:
        status = "Speaking" if self.pipeline.is_speaking else ("Listening" if self.pipeline.is_listening else "Ready")
        disclosure = (
            "AI-generated avatar • Synthetic speech • Practice mode"
            if self.pipeline.mode == "practice"
            else "DISCLOSED AI AVATAR • Synthetic speech • Consent active"
        )
        frame = self.pipeline.avatar.render_frame(
            audio_level=self.pipeline.audio_level,
            speaking=self.pipeline.is_speaking,
            status_text=status,
            disclosure_text=disclosure,
        )
        pix = _pil_to_qpixmap(frame)
        scaled = pix.scaled(
            self.avatar_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.avatar_label.setPixmap(scaled)

    def _update_status_badges(self) -> None:
        status = self.pipeline.get_status()
        backends = status["backends"]
        self.backend_badge.setText(
            f"STT: {backends['stt']}  |  RAG: {backends['rag']}  |  TTS: {backends['tts']}"
        )
        if status["listening"]:
            self.audio_status_badge.setText("Audio: Listening")
            self.audio_status_badge.setObjectName("BadgeGreen")
            self.listen_btn.setText("Stop Listening")
        else:
            self.audio_status_badge.setText("Audio: Standby")
            self.audio_status_badge.setObjectName("Badge")
            self.listen_btn.setText("Start Listening")
        self.audio_status_badge.style().unpolish(self.audio_status_badge)
        self.audio_status_badge.style().polish(self.audio_status_badge)

    def _refresh_devices(self) -> None:
        self.device_combo.clear()
        self.device_combo.addItem("System Default Input", "")
        for dev in list_input_devices():
            tag = " [Loopback]" if dev.is_loopback_hint else ""
            self.device_combo.addItem(f"{dev.name}{tag}", dev.name)

    def _refresh_knowledge(self) -> None:
        self.kb_list.clear()
        docs = self.pipeline.rag.list_documents()
        for doc in docs:
            kb_kb = max(1, doc["size_bytes"] // 1024)
            self.kb_list.addItem(f"[{doc['category'].upper()}] {doc['name']}  ({kb_kb} KB)")
        self.kb_info_label.setText(
            f"Backend: {self.pipeline.rag.backend_name}  •  "
            f"Documents: {len(docs)}  •  Indexed chunks: {self.pipeline.rag.chunk_count}"
        )

    def _refresh_history(self) -> None:
        self.history_list.clear()
        turns = self.pipeline.history.list_turns(limit=100, search=self.history_search.text())
        for turn in turns:
            preview = turn["question"].replace("\n", " ")[:72]
            item = QListWidgetItem(f"{turn['created_at'][:19].replace('T', ' ')} — {preview}")
            item.setData(Qt.ItemDataRole.UserRole, turn)
            self.history_list.addItem(item)

    def _on_mode_changed(self) -> None:
        self.pipeline.mode = self.mode_combo.currentData()

    def _on_consent_toggled(self, checked: bool) -> None:
        self.pipeline.consent_acknowledged = checked

    def _on_speak_toggled(self, checked: bool) -> None:
        self.pipeline.speak_enabled = checked

    def _toggle_listening(self) -> None:
        if self.pipeline.is_listening:
            self.pipeline.stop_listening()
            self._update_status_badges()
            return

        if not self.consent_checkbox.isChecked():
            QMessageBox.information(
                self,
                "Consent Required",
                "Confirm that meeting participants are notified and consent to AI audio capture "
                "before starting live listening.",
            )
            return

        device = self.device_combo.currentData() or None
        try:
            self.pipeline.start_listening(device=device)
        except Exception as exc:
            QMessageBox.warning(self, "Audio Capture Error", str(exc))
        self._update_status_badges()

    def _on_ask_clicked(self) -> None:
        question = self.manual_question_input.text().strip()
        if not question:
            return
        self.manual_question_input.clear()
        self.answer_display.clear()
        self.voice_status_label.setText("Voice: Thinking...")
        self.bridge.submit(self.pipeline.ask(question, speak=self.speak_checkbox.isChecked()))

    def _on_interrupt(self) -> None:
        self.bridge.submit(self.pipeline.interrupt())
        self.voice_status_label.setText("Voice: Interrupted")

    def _on_load_portrait(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Front-Facing Portrait Photo",
            "",
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not path:
            return
        dest = self.pipeline.settings.assets_dir / "avatar" / "portrait.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        self.pipeline.avatar.set_portrait(dest)

    def _on_upload_doc(self, category: str) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            f"Add {category.title()} Document",
            "",
            "Documents (*.md *.txt *.pdf)",
        )
        for p in paths:
            file_path = Path(p)
            try:
                self.pipeline.rag.add_document(file_path.name, file_path.read_bytes(), category=category)
            except Exception as exc:
                QMessageBox.warning(self, "Upload Error", str(exc))
        self._refresh_knowledge()

    def _on_reindex(self) -> None:
        self.pipeline.rag.rebuild_index()
        self._refresh_knowledge()

    def _on_history_selected(self) -> None:
        items = self.history_list.selectedItems()
        if not items:
            self.history_detail.clear()
            return
        turn = items[0].data(Qt.ItemDataRole.UserRole)
        src_names = ", ".join(s.get("source", "") for s in turn.get("sources", [])) or "None"
        self.history_detail.setPlainText(
            f"Q: {turn['question']}\n\n"
            f"A: {turn['answer']}\n\n"
            f"Sources: {src_names} | LLM: {turn['llm_backend']} | Latency: {turn['latency_ms']} ms"
        )

    def _on_delete_selected_turn(self) -> None:
        items = self.history_list.selectedItems()
        if not items:
            return
        turn = items[0].data(Qt.ItemDataRole.UserRole)
        self.pipeline.history.delete_turn(turn["id"])
        self._refresh_history()
        self.history_detail.clear()

    def _on_clear_history(self) -> None:
        reply = QMessageBox.question(
            self,
            "Delete All History",
            "Permanently delete all saved sessions and Q&A history from local SQLite?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.pipeline.history.clear_all()
            self._refresh_history()
            self.history_detail.clear()

    def _handle_event(self, event: CopilotEvent) -> None:
        etype = event.type
        data = event.payload

        if etype == "transcript.partial":
            self.question_display.setPlainText(f"[Listening...] {data.get('text', '')}")
        elif etype == "transcript.final":
            self.question_display.setPlainText(data.get("text", ""))
        elif etype == "answer.chunk":
            self.answer_display.setPlainText(data.get("text", ""))
        elif etype == "answer.generated":
            self.answer_display.setPlainText(data.get("answer", ""))
            sources = data.get("sources", [])
            names = [s.get("source", "?") for s in sources]
            unique_names = list(dict.fromkeys(names))
            src_str = ", ".join(unique_names) if unique_names else "None matched"
            self.sources_label.setText(
                f"Sources: {src_str}  •  Model: {data.get('llm_backend', '')}  •  "
                f"{data.get('latency_ms', 0)} ms"
            )
            self._refresh_history()
            self.voice_status_label.setText("Voice: Synthesizing...")
        elif etype == "speech.started":
            self.voice_status_label.setText(f"Voice: Speaking ({data.get('backend', '')})")
        elif etype == "speech.finished":
            label = "Interrupted" if data.get("interrupted") else "Ready"
            self.voice_status_label.setText(f"Voice: {label}")
        elif etype == "session.status":
            self._update_status_badges()
        elif etype == "session.error":
            self.voice_status_label.setText(f"Error: {data.get('message', '')[:60]}")

    def closeEvent(self, event) -> None:
        self._avatar_timer.stop()
        self.bridge.shutdown()
        super().closeEvent(event)


def launch_desktop_ui(settings: Settings | None = None, pipeline: CopilotPipeline | None = None) -> int:
    import sys

    app = QApplication.instance() or QApplication(sys.argv)
    pipe = pipeline or CopilotPipeline(settings or Settings.from_env())
    window = AvatarCopilotWindow(pipe)
    window.show()
    return app.exec()
