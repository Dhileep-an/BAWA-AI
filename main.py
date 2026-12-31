"""Modern dark-themed Tkinter desktop GUI for BAWA AI.

Runs completely offline using the local Ollama server (`phi4-mini` and
`nomic-embed-text`), SQLite conversation memory (`data/bawa.db`), and
SQLite local document intelligence (`data/documents.db`).
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, scrolledtext
from typing import Any

from ai_engine import AIEngine, AIEngineError, MODEL_NAME, OLLAMA_HOST
from document_search import (
    DocumentRAG,
    DocumentRetriever,
    EmbeddingError,
    IndexError as DocIndexError,
    SearchResult,
    format_citations,
)
from memory import ConversationMemory, DEFAULT_CONTEXT_LIMIT, MemoryError

# Dark theme palette
BG_DARK = "#0f1117"
BG_PANEL = "#161b26"
BG_CHAT = "#111520"
BG_INPUT = "#1c2230"
BORDER = "#2a3245"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"
ACCENT = "#4f8cff"
ACCENT_HOVER = "#3b76e6"
DANGER = "#d9534f"
DANGER_HOVER = "#c9302c"
STATUS_OK = "#3fb950"
STATUS_WARN = "#d29922"
STATUS_ERR = "#f85149"


class BawaApp:
    """Main Tkinter application controller for BAWA AI."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("BAWA AI — Offline Personal Assistant")
        self.root.geometry("1180x720")
        self.root.minsize(820, 520)
        self.root.configure(bg=BG_DARK)

        self.engine = AIEngine(host=OLLAMA_HOST, model=MODEL_NAME)
        self.memory: ConversationMemory | None = None
        self.retriever: DocumentRetriever | None = None
        self.rag: DocumentRAG | None = None
        self.last_sources: list[SearchResult] = []
        self.indexed_doc_ids: list[int] = []

        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.stop_event = threading.Event()
        self.is_generating = False
        self.is_indexing = False
        self.is_closing = False
        self.use_docs_var = tk.BooleanVar(value=False)

        self._build_ui()
        self._init_memory()
        self._init_document_search()
        self._load_saved_history()
        self._refresh_document_list()
        self._start_status_check()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(40, self._process_queue)

    def _build_ui(self) -> None:
        # Header bar
        header = tk.Frame(
            self.root, bg=BG_PANEL, height=58, bd=0,
            highlightthickness=1, highlightbackground=BORDER,
        )
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        title_frame = tk.Frame(header, bg=BG_PANEL)
        title_frame.pack(side=tk.LEFT, padx=18, pady=8)

        tk.Label(
            title_frame, text="BAWA AI", font=("Segoe UI", 15, "bold"),
            fg=TEXT_PRIMARY, bg=BG_PANEL,
        ).pack(side=tk.LEFT)

        tk.Label(
            title_frame, text=f"  •  {MODEL_NAME}", font=("Segoe UI", 10),
            fg=ACCENT, bg=BG_PANEL,
        ).pack(side=tk.LEFT, pady=(3, 0))

        right_frame = tk.Frame(header, bg=BG_PANEL)
        right_frame.pack(side=tk.RIGHT, padx=16, pady=10)

        self.status_dot = tk.Label(
            right_frame, text="●", font=("Segoe UI", 11),
            fg=STATUS_WARN, bg=BG_PANEL,
        )
        self.status_dot.pack(side=tk.LEFT, padx=(0, 5))

        self.status_label = tk.Label(
            right_frame, text="Checking Ollama...", font=("Segoe UI", 9),
            fg=TEXT_MUTED, bg=BG_PANEL,
        )
        self.status_label.pack(side=tk.LEFT, padx=(0, 12))

        tk.Button(
            right_frame, text="Reconnect", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=BG_INPUT, activebackground=BORDER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, padx=10, pady=4,
            cursor="hand2", command=self._start_status_check,
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            right_frame, text="Clear Chat", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=DANGER, activebackground=DANGER_HOVER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, padx=10, pady=4,
            cursor="hand2", command=self._on_clear_chat,
        ).pack(side=tk.LEFT)

        # Main horizontal container: Chat (left) + Documents (right)
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True)

        chat_side = tk.Frame(body, bg=BG_DARK)
        chat_side.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        docs_side = tk.Frame(
            body, bg=BG_PANEL, width=320,
            highlightthickness=1, highlightbackground=BORDER,
        )
        docs_side.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 0))
        docs_side.pack_propagate(False)

        # --- Chat side ---
        chat_container = tk.Frame(chat_side, bg=BG_DARK, padx=14, pady=12)
        chat_container.pack(fill=tk.BOTH, expand=True)

        self.chat_display = scrolledtext.ScrolledText(
            chat_container, wrap=tk.WORD, font=("Segoe UI", 10),
            bg=BG_CHAT, fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT, padx=14, pady=12, state=tk.DISABLED,
            highlightthickness=1, highlightbackground=BORDER, borderwidth=0,
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True)

        self.chat_display.tag_configure("user_header", foreground="#79c0ff", font=("Segoe UI", 9, "bold"), spacing1=10)
        self.chat_display.tag_configure("assistant_header", foreground="#56d364", font=("Segoe UI", 9, "bold"), spacing1=10)
        self.chat_display.tag_configure("system_msg", foreground=STATUS_WARN, font=("Segoe UI", 9, "italic"), spacing1=6, spacing3=4)
        self.chat_display.tag_configure("error_msg", foreground=STATUS_ERR, font=("Segoe UI", 9, "italic"), spacing1=6, spacing3=4)
        self.chat_display.tag_configure("citation_msg", foreground=TEXT_MUTED, font=("Segoe UI", 8), spacing1=2, spacing3=6)
        self.chat_display.tag_configure("timestamp", foreground=TEXT_MUTED, font=("Segoe UI", 8))
        self.chat_display.tag_configure("body", foreground=TEXT_PRIMARY, font=("Segoe UI", 10), spacing1=2, spacing3=4)

        input_bar = tk.Frame(
            chat_side, bg=BG_PANEL, padx=14, pady=10,
            highlightthickness=1, highlightbackground=BORDER,
        )
        input_bar.pack(fill=tk.X, side=tk.BOTTOM)

        top_opts = tk.Frame(input_bar, bg=BG_PANEL)
        top_opts.pack(fill=tk.X, pady=(0, 6))

        tk.Checkbutton(
            top_opts,
            text="Answer using imported documents (RAG)",
            variable=self.use_docs_var,
            font=("Segoe UI", 9),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=TEXT_PRIMARY,
        ).pack(side=tk.LEFT)

        input_row = tk.Frame(input_bar, bg=BG_PANEL)
        input_row.pack(fill=tk.X)

        self.input_text = tk.Text(
            input_row, height=3, wrap=tk.WORD, font=("Segoe UI", 10),
            bg=BG_INPUT, fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT, padx=10, pady=8,
            highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
        )
        self.input_text.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.input_text.bind("<Return>", self._on_enter_pressed)
        self.input_text.focus_set()

        btn_col = tk.Frame(input_row, bg=BG_PANEL)
        btn_col.pack(side=tk.RIGHT, fill=tk.Y)

        self.send_btn = tk.Button(
            btn_col, text="Send", font=("Segoe UI", 10, "bold"),
            fg=TEXT_PRIMARY, bg=ACCENT, activebackground=ACCENT_HOVER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, width=10, pady=6,
            cursor="hand2", command=self._on_send,
        )
        self.send_btn.pack(side=tk.TOP, pady=(0, 6))

        self.stop_btn = tk.Button(
            btn_col, text="Stop", font=("Segoe UI", 9),
            fg=TEXT_MUTED, bg=BG_INPUT, activebackground=BORDER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, width=10, pady=4,
            state=tk.DISABLED, cursor="hand2", command=self._on_stop,
        )
        self.stop_btn.pack(side=tk.TOP)

        # --- Documents side panel ---
        tk.Label(
            docs_side, text="Documents", font=("Segoe UI", 12, "bold"),
            fg=TEXT_PRIMARY, bg=BG_PANEL, anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(12, 6))

        btn_grid = tk.Frame(docs_side, bg=BG_PANEL)
        btn_grid.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.import_files_btn = tk.Button(
            btn_grid, text="Import Files", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=ACCENT, activebackground=ACCENT_HOVER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, pady=5,
            cursor="hand2", command=self._on_import_files,
        )
        self.import_files_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 6))

        self.import_folder_btn = tk.Button(
            btn_grid, text="Import Folder", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=BG_INPUT, activebackground=BORDER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, pady=5,
            cursor="hand2", command=self._on_import_folder,
        )
        self.import_folder_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 6))

        self.reindex_btn = tk.Button(
            btn_grid, text="Reindex", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=BG_INPUT, activebackground=BORDER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, pady=5,
            cursor="hand2", command=self._on_reindex,
        )
        self.reindex_btn.grid(row=1, column=0, sticky="ew", padx=(0, 4))

        self.remove_doc_btn = tk.Button(
            btn_grid, text="Remove Document", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=DANGER, activebackground=DANGER_HOVER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, pady=5,
            cursor="hand2", command=self._on_remove_document,
        )
        self.remove_doc_btn.grid(row=1, column=1, sticky="ew", padx=(4, 0))

        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        tk.Label(
            docs_side, text="Indexed Files:", font=("Segoe UI", 9),
            fg=TEXT_MUTED, bg=BG_PANEL, anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(2, 2))

        list_frame = tk.Frame(docs_side, bg=BG_PANEL)
        list_frame.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.doc_listbox = tk.Listbox(
            list_frame, height=6, font=("Segoe UI", 9),
            bg=BG_CHAT, fg=TEXT_PRIMARY, selectbackground=ACCENT,
            selectforeground=TEXT_PRIMARY, relief=tk.FLAT,
            highlightthickness=1, highlightbackground=BORDER,
        )
        self.doc_listbox.pack(fill=tk.X, expand=True)

        tk.Label(
            docs_side, text="Search Documents:", font=("Segoe UI", 9),
            fg=TEXT_MUTED, bg=BG_PANEL, anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(2, 2))

        search_row = tk.Frame(docs_side, bg=BG_PANEL)
        search_row.pack(fill=tk.X, padx=12, pady=(0, 6))

        self.search_entry = tk.Entry(
            search_row, font=("Segoe UI", 9), bg=BG_INPUT, fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY, relief=tk.FLAT,
            highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
        )
        self.search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
        self.search_entry.bind("<Return>", lambda _e: self._on_search_docs())

        self.search_btn = tk.Button(
            search_row, text="Search", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=ACCENT, activebackground=ACCENT_HOVER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, padx=10, pady=4,
            cursor="hand2", command=self._on_search_docs,
        )
        self.search_btn.pack(side=tk.RIGHT)

        self.view_sources_btn = tk.Button(
            docs_side, text="View Sources", font=("Segoe UI", 9),
            fg=TEXT_PRIMARY, bg=BG_INPUT, activebackground=BORDER,
            activeforeground=TEXT_PRIMARY, relief=tk.FLAT, pady=4,
            cursor="hand2", command=self._on_view_sources,
        )
        self.view_sources_btn.pack(fill=tk.X, padx=12, pady=(0, 6))

        self.doc_status_label = tk.Label(
            docs_side, text="Ready.", font=("Segoe UI", 8),
            fg=TEXT_MUTED, bg=BG_PANEL, anchor="w", wraplength=296, justify=tk.LEFT,
        )
        self.doc_status_label.pack(fill=tk.X, padx=12, pady=(0, 4))

        self.search_results_text = scrolledtext.ScrolledText(
            docs_side, wrap=tk.WORD, font=("Segoe UI", 8),
            bg=BG_CHAT, fg=TEXT_PRIMARY, relief=tk.FLAT,
            padx=8, pady=6, state=tk.DISABLED,
            highlightthickness=1, highlightbackground=BORDER, borderwidth=0,
        )
        self.search_results_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

    # --- Initialization ---
    def _init_memory(self) -> None:
        try:
            self.memory = ConversationMemory()
        except MemoryError as exc:
            self.memory = None
            self._append_notice(f"Database warning: {exc}. Chat will continue without saving.", is_error=True)

    def _init_document_search(self) -> None:
        try:
            self.retriever = DocumentRetriever()
            self.rag = DocumentRAG(self.retriever, self.engine)
        except Exception as exc:
            self.retriever = None
            self.rag = None
            self._set_doc_status(f"Document index unavailable: {exc}")

    def _load_saved_history(self) -> None:
        if not self.memory:
            return
        try:
            history = self.memory.get_history()
        except MemoryError as exc:
            self._append_notice(f"Could not restore history: {exc}", is_error=True)
            return

        if not history:
            self._append_notice(
                "Welcome to BAWA AI. Everything runs locally on your laptop with phi4-mini."
            )
            return

        for msg in history:
            self._append_message_header(msg["role"], msg["timestamp"])
            self._append_text(msg["content"] + "\n", "body")
        self._scroll_to_end()

    def _refresh_document_list(self) -> None:
        self.doc_listbox.delete(0, tk.END)
        self.indexed_doc_ids.clear()
        if not self.retriever:
            return
        try:
            docs = self.retriever.list_documents()
        except DocIndexError as exc:
            self._set_doc_status(f"Error listing docs: {exc}")
            return
        for doc in docs:
            self.indexed_doc_ids.append(doc.id)
            self.doc_listbox.insert(tk.END, f"{doc.filename} ({doc.chunk_count} chunks)")

    def _start_status_check(self) -> None:
        self.status_dot.configure(fg=STATUS_WARN)
        self.status_label.configure(text="Checking Ollama...")

        def worker() -> None:
            server_ok, model_ok, message = self.engine.check_status()
            self.ui_queue.put(("status", (server_ok, model_ok, message)))

        threading.Thread(target=worker, daemon=True).start()

    # --- Chat actions ---
    def _on_enter_pressed(self, event: tk.Event) -> str | None:
        if event.state & 0x1:  # Shift+Enter inserts newline
            return None
        self._on_send()
        return "break"

    def _on_send(self) -> None:
        if self.is_generating:
            return
        user_text = self.input_text.get("1.0", tk.END).strip()
        if not user_text:
            self._append_notice("Please type a message before sending.")
            return

        self.input_text.delete("1.0", tk.END)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self.memory:
            try:
                timestamp = self.memory.add_message("user", user_text)
            except MemoryError as exc:
                self._append_notice(f"Failed to save your message: {exc}", is_error=True)

        self._append_message_header("user", timestamp)
        self._append_text(user_text + "\n", "body")
        self._scroll_to_end()

        use_rag = self.use_docs_var.get() and self.rag is not None

        if self.memory and not use_rag:
            try:
                context = self.memory.get_context(DEFAULT_CONTEXT_LIMIT)
            except MemoryError:
                context = [{"role": "user", "content": user_text}]
        else:
            context = [{"role": "user", "content": user_text}]

        self.is_generating = True
        self.stop_event.clear()
        self.send_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL, fg=TEXT_PRIMARY)

        assistant_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._append_message_header("assistant", assistant_ts)

        def worker() -> None:
            chunks: list[str] = []
            interrupted = False
            error_msg: str | None = None
            retrieved: list[SearchResult] = []
            try:
                if use_rag and self.rag is not None:
                    retrieved = self.rag.retrieve(user_text, top_k=5)
                    self.ui_queue.put(("sources", retrieved))
                    if not retrieved:
                        msg = "No relevant passages were found in the imported documents."
                        chunks.append(msg)
                        self.ui_queue.put(("token", msg))
                    else:
                        for token in self.rag.stream_answer(user_text, retrieved):
                            if self.stop_event.is_set() or self.is_closing:
                                interrupted = True
                                break
                            chunks.append(token)
                            self.ui_queue.put(("token", token))
                else:
                    for token in self.engine.stream_chat(context):
                        if self.stop_event.is_set() or self.is_closing:
                            interrupted = True
                            break
                        chunks.append(token)
                        self.ui_queue.put(("token", token))
            except (AIEngineError, EmbeddingError, DocIndexError) as exc:
                error_msg = str(exc)
            except Exception as exc:
                error_msg = f"Unexpected error: {exc}"
            finally:
                full_reply = "".join(chunks).strip()
                citations = format_citations(retrieved) if (use_rag and retrieved) else ""
                self.ui_queue.put(("done", (full_reply, interrupted, error_msg, citations)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_stop(self) -> None:
        if self.is_generating:
            self.stop_event.set()

    def _on_clear_chat(self) -> None:
        if self.is_generating:
            self.stop_event.set()
        if not messagebox.askyesno("Clear Chat", "Delete all saved conversation history from local storage?"):
            return
        if self.memory:
            try:
                self.memory.clear_history()
            except MemoryError as exc:
                self._append_notice(f"Failed to clear database: {exc}", is_error=True)
                return
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.configure(state=tk.DISABLED)
        self._append_notice("Chat history cleared.")

    # --- Document actions ---
    def _set_doc_buttons_enabled(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        for btn in (self.import_files_btn, self.import_folder_btn, self.reindex_btn, self.remove_doc_btn, self.search_btn):
            btn.configure(state=state)

    def _on_import_files(self) -> None:
        if not self.retriever or self.is_indexing:
            return
        paths = filedialog.askopenfilenames(
            title="Select Documents to Import",
            filetypes=[
                ("Supported Documents", "*.pdf *.docx *.txt *.md"),
                ("PDF Files", "*.pdf"),
                ("Word Documents", "*.docx"),
                ("Text & Markdown", "*.txt *.md"),
                ("All Files", "*.*"),
            ],
        )
        if not paths:
            return
        self.is_indexing = True
        self._set_doc_buttons_enabled(False)
        self._set_doc_status(f"Indexing {len(paths)} file(s)...")

        def worker() -> None:
            ok, fail, msgs = self.retriever.index_files(
                list(paths),
                on_progress=lambda m: self.ui_queue.put(("doc_status", m)),
            )
            self.ui_queue.put(("doc_done", f"Imported {ok} file(s), {fail} failed.\n" + "\n".join(msgs)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_import_folder(self) -> None:
        if not self.retriever or self.is_indexing:
            return
        folder = filedialog.askdirectory(title="Select Folder to Import Documents")
        if not folder:
            return
        self.is_indexing = True
        self._set_doc_buttons_enabled(False)
        self._set_doc_status("Scanning and indexing folder...")

        def worker() -> None:
            try:
                ok, fail, msgs = self.retriever.index_folder(
                    folder,
                    on_progress=lambda m: self.ui_queue.put(("doc_status", m)),
                )
                summary = f"Folder import: {ok} indexed, {fail} failed.\n" + "\n".join(msgs)
            except Exception as exc:
                summary = f"Folder import failed: {exc}"
            self.ui_queue.put(("doc_done", summary))

        threading.Thread(target=worker, daemon=True).start()

    def _on_reindex(self) -> None:
        if not self.retriever or self.is_indexing:
            return
        self.is_indexing = True
        self._set_doc_buttons_enabled(False)
        self._set_doc_status("Checking for modified documents...")

        def worker() -> None:
            ok, fail, msgs = self.retriever.reindex_modified(
                on_progress=lambda m: self.ui_queue.put(("doc_status", m)),
            )
            self.ui_queue.put(("doc_done", f"Reindex: {ok} updated, {fail} skipped/failed.\n" + "\n".join(msgs)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_remove_document(self) -> None:
        if not self.retriever:
            return
        selection = self.doc_listbox.curselection()
        if not selection:
            messagebox.showinfo("Remove Document", "Select a document from the list first.")
            return
        idx = selection[0]
        doc_id = self.indexed_doc_ids[idx]
        label = self.doc_listbox.get(idx)
        if not messagebox.askyesno("Remove Document", f"Remove '{label}' from the local index?"):
            return
        try:
            self.retriever.remove_document(doc_id)
            self._refresh_document_list()
            self._set_doc_status(f"Removed: {label}")
        except DocIndexError as exc:
            self._set_doc_status(f"Remove failed: {exc}")

    def _on_search_docs(self) -> None:
        if not self.retriever:
            return
        query = self.search_entry.get().strip()
        if not query:
            self._set_doc_status("Enter a search query first.")
            return
        self._set_doc_status("Searching documents...")

        def worker() -> None:
            try:
                results = self.retriever.search(query, top_k=5)
                self.ui_queue.put(("search_done", (results, None)))
            except Exception as exc:
                self.ui_queue.put(("search_done", ([], str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    def _on_view_sources(self) -> None:
        if not self.last_sources:
            self._show_search_text("No retrieved sources yet. Search documents or ask a RAG question.")
            return
        self._show_search_text(format_citations(self.last_sources))

    # --- UI Queue Pump ---
    def _process_queue(self) -> None:
        if self.is_closing:
            return
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "status":
                    server_ok, model_ok, message = payload
                    if server_ok and model_ok:
                        self.status_dot.configure(fg=STATUS_OK)
                        self.status_label.configure(text="Online (Local)", fg=STATUS_OK)
                    elif server_ok and not model_ok:
                        self.status_dot.configure(fg=STATUS_WARN)
                        self.status_label.configure(text=f"Missing {MODEL_NAME}", fg=STATUS_WARN)
                        self._append_notice(message, is_error=True)
                    else:
                        self.status_dot.configure(fg=STATUS_ERR)
                        self.status_label.configure(text="Ollama Offline", fg=STATUS_ERR)
                elif kind == "token":
                    self._append_text(payload, "body")
                    self._scroll_to_end()
                elif kind == "sources":
                    self.last_sources = payload
                elif kind == "done":
                    full_reply, interrupted, error_msg, citations = payload
                    self._append_text("\n", "body")
                    if error_msg:
                        self._append_notice(error_msg, is_error=True)
                        self.status_dot.configure(fg=STATUS_ERR)
                        self.status_label.configure(text="Ollama Error", fg=STATUS_ERR)
                    elif interrupted:
                        self._append_notice("[Response stopped]")
                    if citations:
                        self._append_text(citations + "\n", "citation_msg")
                        self._show_search_text(citations)
                    if full_reply and self.memory:
                        try:
                            saved_text = f"{full_reply}\n\n{citations}" if citations else full_reply
                            self.memory.add_message("assistant", saved_text)
                        except MemoryError as exc:
                            self._append_notice(f"Failed to save response: {exc}", is_error=True)
                    self.is_generating = False
                    self.send_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED, fg=TEXT_MUTED)
                    self._scroll_to_end()
                elif kind == "doc_status":
                    self._set_doc_status(payload)
                elif kind == "doc_done":
                    self.is_indexing = False
                    self._set_doc_buttons_enabled(True)
                    self._refresh_document_list()
                    self._set_doc_status("Done.")
                    self._show_search_text(payload)
                elif kind == "search_done":
                    results, err = payload
                    if err:
                        self._set_doc_status(f"Search error: {err}")
                        self._show_search_text(f"Search failed: {err}")
                    else:
                        self.last_sources = results
                        self._set_doc_status(f"Found {len(results)} matching passage(s).")
                        self._show_search_text(format_citations(results))
        except queue.Empty:
            pass
        self.root.after(40, self._process_queue)

    # --- Helpers ---
    def _set_doc_status(self, text: str) -> None:
        self.doc_status_label.configure(text=text)

    def _show_search_text(self, text: str) -> None:
        self.search_results_text.configure(state=tk.NORMAL)
        self.search_results_text.delete("1.0", tk.END)
        self.search_results_text.insert(tk.END, text)
        self.search_results_text.configure(state=tk.DISABLED)

    def _append_message_header(self, role: str, timestamp: str) -> None:
        label = "You" if role == "user" else "BAWA"
        tag = "user_header" if role == "user" else "assistant_header"
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"{label}  ", tag)
        self.chat_display.insert(tk.END, f"{timestamp}\n", "timestamp")
        self.chat_display.configure(state=tk.DISABLED)

    def _append_text(self, text: str, tag: str) -> None:
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.insert(tk.END, text, tag)
        self.chat_display.configure(state=tk.DISABLED)

    def _append_notice(self, text: str, is_error: bool = False) -> None:
        tag = "error_msg" if is_error else "system_msg"
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"{text}\n", tag)
        self.chat_display.configure(state=tk.DISABLED)
        self._scroll_to_end()

    def _scroll_to_end(self) -> None:
        self.chat_display.see(tk.END)

    def _on_close(self) -> None:
        self.is_closing = True
        self.stop_event.set()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    BawaApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
