"""Desktop interface for ShapeSort."""

from pathlib import Path

from PIL import Image, ImageOps, ImageQt
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFileDialog, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QMainWindow, QMessageBox, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .app import SAMPLES, analyze, summarize
from .dataset import LABELS, open_image
from .model import load_app_model

STATUS = {"counted": "Đã đếm", "review": "Cần rà", "unreadable": "Lỗi đọc ảnh"}
STYLE = """
QWidget { background: #edf0e9; color: #192e26; font-family: 'Segoe UI', sans-serif; font-size: 14px; }
QLabel { background: transparent; }
#header { background: #244b3d; }
#brand { color: #ffffff; font-size: 34px; font-weight: 700; }
#subtitle { color: #dce8df; }
#muted, #caption { color: #4d6559; }
#panel, #card { background: #ffffff; border: 1px solid #d8e2d8; border-radius: 10px; }
#reviewCard { background: #fff0db; border: 1px solid #e9d4b8; border-radius: 10px; }
#metric { font-size: 12px; font-weight: 600; color: #4d6559; }
#count { font-size: 29px; font-weight: 700; }
#reviewCard #metric, #reviewCard #count { color: #803909; }
#heading { font-size: 17px; font-weight: 700; }
QPushButton { padding: 8px 17px; background: white; border: 1px solid #c9d6cb; border-radius: 6px;
              color: #244b3d; font-weight: 600; }
QPushButton:hover, QPushButton:focus { background: #dceade; border-color: #648a73; }
#primary { background: #285746; border-color: #285746; color: white; }
#primary:hover, #primary:focus { background: #326c55; }
QTableWidget { border: 0; background: white; alternate-background-color: #f4f7f2; }
QTableWidget::item { padding: 5px 8px; }
QTableWidget::item:selected { background: #d1e5d6; color: #193d2d; }
QHeaderView::section { border: 0; background: #e6f0e9; color: #285746; padding: 7px; font-weight: 700; }
#preview { background: #e9f0e8; border-radius: 6px; color: #4d6559; }
#footer { color: #4d6559; font-size: 12px; }
"""


def label(text: str, name: str) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model, self.threshold = load_app_model()
        self.results = []
        self.count_labels = {}
        self.setWindowTitle("ShapeSort · Kiểm kê thẻ hình học")
        self.resize(1090, 650)
        self.setMinimumSize(900, 610)
        self.setStyleSheet(STYLE)

        central = QWidget()
        self.setCentralWidget(central)
        shell = QVBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(28, 14, 28, 16)
        header_layout.setSpacing(1)
        header_layout.addWidget(label("ShapeSort", "brand"))
        header_layout.addWidget(label("Kiểm kê thẻ hình học cho bộ học cụ", "subtitle"))
        shell.addWidget(header)

        content = QVBoxLayout()
        content.setContentsMargins(26, 16, 26, 13)
        content.setSpacing(12)
        shell.addLayout(content, 1)
        controls = QHBoxLayout()
        self.choose_button = QPushButton("Chọn ảnh…")
        self.choose_button.setObjectName("primary")
        self.choose_button.clicked.connect(self.choose_images)
        self.sample_button = QPushButton("Thử ảnh mẫu")
        self.sample_button.clicked.connect(lambda: self.load_batch(list(SAMPLES)))
        controls.addWidget(self.choose_button)
        controls.addWidget(self.sample_button)
        controls.addStretch()
        controls.addWidget(label("Mỗi ảnh chứa một thẻ, đặt gần giữa khung.", "muted"))
        content.addLayout(controls)

        cards = QHBoxLayout()
        for key, title in {**LABELS, "review": "Cần rà", "counted": "Đã đếm"}.items():
            card = QFrame()
            card.setObjectName("reviewCard" if key == "review" else "card")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(14, 8, 14, 6)
            layout.setSpacing(1)
            layout.addWidget(label(title.upper(), "metric"))
            self.count_labels[key] = label("0", "count")
            layout.addWidget(self.count_labels[key])
            cards.addWidget(card, 1)
        content.addLayout(cards)

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self.build_table(), 1)
        body.addWidget(self.build_preview())
        content.addLayout(body, 1)
        self.footer = label("Chưa có ảnh", "footer")
        content.addWidget(self.footer)

    def build_table(self):
        card = QFrame()
        card.setObjectName("panel")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 8)
        layout.addWidget(label("Kết quả theo ảnh", "heading"))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("TỆP ẢNH", "DỰ ĐOÁN", "ĐIỂM", "TRẠNG THÁI"))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(35)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self.show_selected)
        layout.addWidget(self.table)
        return card

    def build_preview(self):
        card = QFrame()
        card.setObjectName("panel")
        card.setFixedWidth(282)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.addWidget(label("Ảnh đang xem", "heading"))
        self.picture = label("Chọn một hàng để xem ảnh", "preview")
        self.picture.setFixedHeight(201)
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.picture)
        self.caption = label("", "caption")
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        layout.addStretch()
        return card

    def show_selected(self):
        selected = self.table.selectedItems()
        self.caption.clear()
        if not selected:
            self.picture.setText("Chọn một hàng để xem ảnh")
            return
        result = self.results[selected[0].row()]
        if result.status == "unreadable":
            self.picture.setText("Không đọc được ảnh")
            self.caption.setText(result.path.name)
            return
        try:
            image = ImageOps.contain(open_image(result.path), (250, 194), Image.Resampling.LANCZOS)
        except (OSError, ValueError, Image.DecompressionBombError):
            self.picture.setText("Không mở được ảnh xem trước")
        else:
            self.picture.setPixmap(QPixmap.fromImage(ImageQt.ImageQt(image)))
        status = "Cần kiểm tra thủ công" if result.status == "review" else "Đã đưa vào bộ đếm"
        self.caption.setText(f"{LABELS[result.label]} · {result.confidence:.1%}\n{status}")

    def choose_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Chọn ảnh cho lô kiểm kê", "",
                                               "Ảnh (*.jpg *.jpeg *.png *.webp *.bmp);;Mọi tệp (*)")
        if files:
            self.load_batch([Path(file) for file in files])

    def load_batch(self, paths):
        self.results = analyze(paths, self.model, self.threshold)
        summary = summarize(self.results)
        for key, display in self.count_labels.items():
            display.setText(str(summary["counts"][key] if key in LABELS else summary[key]))
        self.table.clearSelection()
        self.table.setRowCount(len(self.results))
        for index, result in enumerate(self.results):
            confidence = "—" if result.confidence is None else f"{result.confidence:.1%}"
            values = (f"{result.path.parent.name}/{result.path.name}", LABELS.get(result.label, "—"),
                      confidence, STATUS[result.status])
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setToolTip(str(result.path))
                if result.status != "counted":
                    item.setBackground(QBrush(QColor("#fff0db")))
                    item.setForeground(QBrush(QColor("#803909")))
                self.table.setItem(index, column, item)
        if self.results:
            first = next((i for i, row in enumerate(self.results) if row.status == "review"), 0)
            self.table.selectRow(first)
            self.table.scrollToItem(self.table.item(first, 0))
        self.footer.setText(f"{summary['total']} ảnh   ·   Ngưỡng tự đếm {self.threshold:.0%}"
                            f"   ·   {summary['unreadable']} lỗi đọc ảnh")


def launch(paths):
    app = QApplication([])
    try:
        window = Window()
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, "Không mở được mô hình", str(error))
        raise SystemExit(1) from error
    if paths:
        window.load_batch(paths)
    window.show()
    app.exec()
