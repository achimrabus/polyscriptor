"""
PyLaia Engine Plugin

Wraps the PyLaia CTC-based HTR inference system as a plugin.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

from htr_engine_base import HTREngine, TranscriptionResult

try:
    from PyQt6.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
        QPushButton, QCheckBox, QLineEdit, QFileDialog,
        QGroupBox, QDoubleSpinBox
    )
    from PyQt6.QtCore import Qt
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False
    QWidget = object

try:
    # Use native Linux implementation (no WSL dependency)
    from inference_pylaia_native import PyLaiaInference, PYLAIA_MODELS, preset_source, _local_file
    PYLAIA_AVAILABLE = True
    PYLAIA_LM_AVAILABLE = False  # Language model not yet implemented
except ImportError:
    PYLAIA_AVAILABLE = False
    PYLAIA_MODELS = {}
    preset_source = lambda info: None
    _local_file = lambda path: None
    PYLAIA_LM_AVAILABLE = False


class PyLaiaEngine(HTREngine):
    """PyLaia CTC-based HTR engine plugin."""

    def __init__(self):
        self.model: Optional[PyLaiaInference] = None
        self.model_lm: Optional[PyLaiaInferenceLM] = None
        self._config_widget: Optional[QWidget] = None

        # Widget references
        self._model_combo: Optional[QComboBox] = None
        self._use_lm_check: Optional[QCheckBox] = None
        self._lm_weight_spin: Optional[QDoubleSpinBox] = None
        self._custom_model_edit: Optional[QLineEdit] = None
        self._custom_lm_edit: Optional[QLineEdit] = None
        self._enable_spaces_check: Optional[QCheckBox] = None

    def get_name(self) -> str:
        return "CRNN-CTC (PyLaia-inspired)"

    def get_description(self) -> str:
        return "Puigcerver CRNN-CTC: clean-room PyTorch reimplementation of the PyLaia architecture"

    def get_aliases(self) -> List[str]:
        return ["crnn-ctc", "CRNN-CTC", "PyLaia"]  # "PyLaia" kept for backward compatibility

    def is_available(self) -> bool:
        return PYLAIA_AVAILABLE

    def get_unavailable_reason(self) -> str:
        if not PYLAIA_AVAILABLE:
            return "CRNN-CTC engine not available. Check that inference_pylaia_native.py exists and dependencies are installed."
        return ""

    def get_config_widget(self) -> QWidget:
        """Create PyLaia configuration panel."""
        if self._config_widget is not None:
            return self._config_widget

        widget = QWidget()
        layout = QVBoxLayout()

        # Model selection
        model_group = QGroupBox("Model Selection")
        model_layout = QVBoxLayout()

        # Preset models
        model_layout.addWidget(QLabel("Preset Model:"))
        self._model_combo = QComboBox()
        self._populate_preset_models()
        self._model_combo.currentTextChanged.connect(self._on_preset_changed)
        model_layout.addWidget(self._model_combo)

        # Custom model path
        model_layout.addWidget(QLabel("Custom Model Path:"))
        custom_layout = QHBoxLayout()
        self._custom_model_edit = QLineEdit()
        self._custom_model_edit.setPlaceholderText("Leave empty to use preset model")
        custom_layout.addWidget(self._custom_model_edit)
        browse_model_btn = QPushButton("Browse...")
        browse_model_btn.clicked.connect(self._browse_model)
        custom_layout.addWidget(browse_model_btn)
        model_layout.addLayout(custom_layout)

        model_group.setLayout(model_layout)
        layout.addWidget(model_group)

        # Language model settings
        lm_group = QGroupBox("Language Model (Optional)")
        lm_layout = QVBoxLayout()

        self._use_lm_check = QCheckBox("Use Language Model")
        self._use_lm_check.setChecked(False)
        self._use_lm_check.toggled.connect(self._on_lm_toggled)
        if not PYLAIA_LM_AVAILABLE:
            self._use_lm_check.setEnabled(False)
            self._use_lm_check.setToolTip("KenLM not available. Install with: pip install kenlm")
        lm_layout.addWidget(self._use_lm_check)

        # LM weight
        weight_layout = QHBoxLayout()
        weight_layout.addWidget(QLabel("LM Weight:"))
        self._lm_weight_spin = QDoubleSpinBox()
        self._lm_weight_spin.setRange(0.0, 10.0)
        self._lm_weight_spin.setValue(1.5)
        self._lm_weight_spin.setSingleStep(0.1)
        self._lm_weight_spin.setToolTip("Higher = more influence from language model")
        self._lm_weight_spin.setEnabled(False)
        weight_layout.addWidget(self._lm_weight_spin)
        weight_layout.addStretch()
        lm_layout.addLayout(weight_layout)

        # Custom LM path
        lm_layout.addWidget(QLabel("Custom LM Path:"))
        custom_lm_layout = QHBoxLayout()
        self._custom_lm_edit = QLineEdit()
        self._custom_lm_edit.setPlaceholderText("Leave empty for auto-detection")
        self._custom_lm_edit.setEnabled(False)
        custom_lm_layout.addWidget(self._custom_lm_edit)
        browse_lm_btn = QPushButton("Browse...")
        browse_lm_btn.clicked.connect(self._browse_lm)
        browse_lm_btn.setEnabled(False)
        self._browse_lm_btn = browse_lm_btn
        custom_lm_layout.addWidget(browse_lm_btn)
        lm_layout.addLayout(custom_lm_layout)

        lm_group.setLayout(lm_layout)
        layout.addWidget(lm_group)

        # Output options
        output_group = QGroupBox("Output Options")
        output_layout = QVBoxLayout()

        self._enable_spaces_check = QCheckBox("Convert <space> tokens to spaces")
        self._enable_spaces_check.setChecked(True)
        self._enable_spaces_check.setToolTip(
            "When enabled, <space> or <SPACE> tokens in the vocabulary are converted to actual spaces.\n"
            "Disable to keep them as literal <space> text."
        )
        output_layout.addWidget(self._enable_spaces_check)

        self._flip_rtl_check = QCheckBox("RTL manuscript (flip line images)")
        self._flip_rtl_check.setChecked(False)
        self._flip_rtl_check.setToolTip(
            "Flip line images horizontally for right-to-left scripts.\n"
            "Required for models trained on RTL manuscripts (Ottoman, Arabic, Hebrew, etc.)\n"
            "with left-to-right transcriptions (Latin transliteration)."
        )
        output_layout.addWidget(self._flip_rtl_check)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        layout.addStretch()
        widget.setLayout(layout)

        self._config_widget = widget
        return widget

    def _populate_preset_models(self):
        """Populate preset models dropdown."""
        if self._model_combo is None:
            return

        self._model_combo.clear()

        if not PYLAIA_MODELS:
            self._model_combo.addItem("No preset models found")
            return

        # Presets whose files are missing here and that are not on Hugging Face
        # cannot load, so they are not offered
        for model_id, info in PYLAIA_MODELS.items():
            if preset_source(info) is not None:
                self._model_combo.addItem(model_id)
        if self._model_combo.count() == 0:
            self._model_combo.addItem("No preset models found")

    def _on_preset_changed(self, preset_name: str):
        """Update when preset changes."""
        # Could add description display here
        pass

    def _on_lm_toggled(self, checked: bool):
        """Enable/disable LM controls."""
        self._lm_weight_spin.setEnabled(checked)
        self._custom_lm_edit.setEnabled(checked)
        self._browse_lm_btn.setEnabled(checked)

    def _browse_model(self):
        """Open file dialog to select model file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self._config_widget,
            "Select CRNN-CTC Model",
            "models",
            "CRNN-CTC Models (*.ckpt *.pth *.pt);;All Files (*)"
        )

        if file_path:
            self._custom_model_edit.setText(file_path)

    def _browse_lm(self):
        """Open file dialog to select LM file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self._config_widget,
            "Select KenLM Model",
            "models",
            "KenLM Models (*.arpa *.klm *.bin);;All Files (*)"
        )

        if file_path:
            self._custom_lm_edit.setText(file_path)

    def get_config(self) -> Dict[str, Any]:
        """Extract configuration from widget controls."""
        if self._config_widget is None:
            return {}

        custom_model = self._custom_model_edit.text().strip()
        preset_model = self._model_combo.currentText()

        config = {
            "model_path": custom_model if custom_model else preset_model,
            "use_lm": self._use_lm_check.isChecked(),
            "lm_weight": self._lm_weight_spin.value(),
            "enable_spaces": self._enable_spaces_check.isChecked(),
            "flip_rtl": self._flip_rtl_check.isChecked(),
        }

        if config["use_lm"]:
            custom_lm = self._custom_lm_edit.text().strip()
            if custom_lm:
                config["lm_path"] = custom_lm

        return config

    def set_config(self, config: Dict[str, Any]):
        """Restore configuration to widget controls."""
        if self._config_widget is None:
            return

        model_path = config.get("model_path", "")

        # Try to find in presets
        idx = self._model_combo.findText(model_path)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
            self._custom_model_edit.clear()
        else:
            self._custom_model_edit.setText(model_path)

        self._use_lm_check.setChecked(config.get("use_lm", False))
        self._lm_weight_spin.setValue(config.get("lm_weight", 1.5))
        self._enable_spaces_check.setChecked(config.get("enable_spaces", True))
        if hasattr(self, '_flip_rtl_check'):
            self._flip_rtl_check.setChecked(config.get("flip_rtl", False))

        if "lm_path" in config:
            self._custom_lm_edit.setText(config["lm_path"])

    def load_model(self, config: Dict[str, Any]) -> bool:
        """Load PyLaia model."""
        try:
            model_path = config.get("model_path", "")
            if not model_path or model_path == "No preset models found":
                return False

            # If it's a preset name, resolve to actual path and syms
            syms_path = None
            if model_path in PYLAIA_MODELS:
                preset_info = PYLAIA_MODELS[model_path]
                if isinstance(preset_info, dict):
                    if preset_source(preset_info) == "hf":
                        # Published model whose files are not here: fetch from the
                        # Hugging Face repo (cached after the first load)
                        try:
                            from huggingface_hub import hf_hub_download
                        except ImportError as exc:
                            raise RuntimeError(
                                "huggingface_hub is required for Hugging Face model presets"
                            ) from exc
                        repo_id = preset_info["repo_id"]
                        model_path = hf_hub_download(
                            repo_id=repo_id,
                            filename=preset_info.get("hf_checkpoint", "best_model.pt"),
                        )
                        syms_path = hf_hub_download(
                            repo_id=repo_id,
                            filename=preset_info.get("hf_syms", "symbols.txt"),
                        )
                    else:
                        model_path = preset_info.get("checkpoint", preset_info.get("path", model_path))
                        syms_path = preset_info.get("syms")
                        # Registry paths are relative to the repository root
                        model_path = str(_local_file(model_path) or model_path)
                        if syms_path:
                            syms_path = str(_local_file(syms_path) or syms_path)
                # If preset_info is just a string, use it as the path
                elif isinstance(preset_info, str):
                    model_path = preset_info

            use_lm = config.get("use_lm", False)

            # Unload previous model
            self.unload_model()

            if use_lm and PYLAIA_LM_AVAILABLE:
                # Load with language model
                lm_weight = config.get("lm_weight", 1.5)
                lm_path = config.get("lm_path")

                self.model_lm = PyLaiaInferenceLM(
                    model_path=model_path,
                    lm_path=lm_path,
                    lm_weight=lm_weight
                )
                self.model = None
            else:
                # Load without language model
                # PyLaiaInference expects checkpoint_path, syms_path, and enable_spaces
                enable_spaces = config.get("enable_spaces", True)
                # batch_processing.py passes --device here; without it the reader
                # picked cuda whenever a GPU was visible, even for --device cpu
                device = config.get("device")
                if device in (None, "", "auto"):
                    device = None
                self.model = PyLaiaInference(
                    checkpoint_path=model_path,
                    syms_path=syms_path,
                    enable_spaces=enable_spaces,
                    device=device
                )
                self.model_lm = None

            return True

        except Exception as e:
            import traceback
            print(f"Error loading PyLaia model: {e}")
            print(traceback.format_exc())
            self.model = None
            self.model_lm = None
            return False

    def unload_model(self):
        """Unload model from memory."""
        if self.model is not None:
            del self.model
            self.model = None

        if self.model_lm is not None:
            del self.model_lm
            self.model_lm = None

        # Free GPU memory
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None or self.model_lm is not None

    def get_model_files(self):
        """Checkpoint and symbol table as actually resolved by the reader."""
        if self.model is not None:
            return [str(self.model.checkpoint_path), str(self.model.syms_path)]
        if self.model_lm is not None:
            files = [getattr(self.model_lm, a, None) for a in ("checkpoint_path", "model_path", "lm_path")]
            files = [str(f) for f in files if f]
            return files or None
        return None

    def transcribe_line(self, image: np.ndarray, config: Optional[Dict[str, Any]] = None) -> TranscriptionResult:
        """Transcribe a line image with PyLaia."""
        if not self.is_model_loaded():
            return TranscriptionResult(text="[Model not loaded]", confidence=0.0)

        try:
            # Convert numpy to PIL
            from PIL import Image as PILImage
            if isinstance(image, np.ndarray):
                pil_image = PILImage.fromarray(image)
            else:
                pil_image = image

            # Flip horizontally for RTL scripts
            if config and config.get("flip_rtl", False):
                pil_image = pil_image.transpose(PILImage.FLIP_LEFT_RIGHT)

            # PyLaiaInferenceWSL uses transcribe() which returns (text, confidence) tuple
            # Use LM version if available (not yet implemented for WSL)
            model = self.model_lm if self.model_lm is not None else self.model
            result = model.transcribe(pil_image)

            # Result is a tuple: (text, confidence)
            if isinstance(result, tuple):
                text, confidence = result
            else:
                # Fallback for dict-style results
                text = result.get("text", "")
                confidence = result.get("confidence", 1.0)

            metadata = {"model": "pylaia"}
            # The inference swallows its exceptions and returns ("", 0.0); its
            # last_error tells a failed line from a blank one
            error = getattr(model, "last_error", None)
            if error:
                metadata["error"] = error
            return TranscriptionResult(
                text=text,
                confidence=confidence,
                metadata=metadata
            )

        except Exception as e:
            import traceback
            print(f"Error in PyLaia transcription: {e}")
            print(traceback.format_exc())
            return TranscriptionResult(text=f"[Error: {e}]", confidence=0.0,
                                       metadata={"model": "pylaia", "error": f"{type(e).__name__}: {e}"})

    def get_capabilities(self) -> Dict[str, bool]:
        """PyLaia capabilities."""
        return {
            "batch_processing": False,  # Could be implemented
            "confidence_scores": True,  # CTC provides confidence
            "beam_search": False,  # CTC uses greedy/beam decoding
            "language_model": PYLAIA_LM_AVAILABLE,  # Optional KenLM
            "preprocessing": False,  # External preprocessing recommended
        }
