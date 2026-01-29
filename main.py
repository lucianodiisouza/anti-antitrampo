#!/usr/bin/env python3
"""
Attention Monitor - Desktop Application

Monitors your webcam and plays a video when you're not
paying attention (looking away or using your phone).

Usage:
    python main.py
"""

import sys
import os
from pathlib import Path

# Force unbuffered output for debugging
os.environ['PYTHONUNBUFFERED'] = '1'

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

print("[Main] Starting application...", flush=True)

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt


def main():
    """Main entry point."""
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # Create application
    app = QApplication(sys.argv)
    app.setApplicationName("Attention Monitor")
    app.setOrganizationName("AttentionMonitor")

    # Set dark theme
    app.setStyleSheet("""
        QMainWindow, QWidget {
            background-color: #1e1e1e;
            color: #e0e0e0;
        }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #444;
            border-radius: 8px;
            margin-top: 12px;
            padding-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
            color: #4CAF50;
        }
        QPushButton {
            background-color: #333;
            border: 1px solid #555;
            border-radius: 5px;
            padding: 8px 16px;
            color: #e0e0e0;
        }
        QPushButton:hover {
            background-color: #444;
        }
        QPushButton:pressed {
            background-color: #222;
        }
        QSlider::groove:horizontal {
            border: 1px solid #444;
            height: 8px;
            background: #333;
            border-radius: 4px;
        }
        QSlider::handle:horizontal {
            background: #4CAF50;
            border: 1px solid #4CAF50;
            width: 18px;
            margin: -5px 0;
            border-radius: 9px;
        }
        QSlider::handle:horizontal:hover {
            background: #5CBF60;
        }
        QCheckBox {
            spacing: 8px;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
            border-radius: 4px;
            border: 2px solid #555;
        }
        QCheckBox::indicator:checked {
            background-color: #4CAF50;
            border-color: #4CAF50;
        }
        QStatusBar {
            background-color: #252525;
            color: #888;
        }
        QLabel {
            color: #e0e0e0;
        }
    """)

    # Import and create main window (import here to avoid circular imports)
    from src.app import MainWindow

    window = MainWindow()
    window.show()

    # Run application
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
