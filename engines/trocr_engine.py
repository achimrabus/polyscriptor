"""
TrOCR Engine Plugin

Wraps the TrOCR HTR inference system as a plugin for the unified GUI.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

from htr_engine_base import HTREngine, TranscriptionResult, hf_model_files

try:
    from PyQt6.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
        QPushButton, QSpinBox, QCheckBox, QLineEdit, QFileDialog,
        QGroupBox, QRadioButton, QButtonGroup
    )
    from PyQt6.QtCore import Qt
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False
    QWidget = object

try:
    from inference_page import TrOCRInference
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False


# The n-gram repeat block as a user setting. Defined once here so that every front end
# offers the same field with the same default and explanation: the web form and the
# PyQt spin box are both built from this dict.
REPEAT_BLOCK_FIELD = {
    "key": "no_repeat_ngram_size",
    "type": "number",
    "label": "Repeat block (n-gram size)",
    "min": 0,
    "max": 10,
    "default": 0,
    "hint": ("0 = off (recommended). N forbids any sequence of N tokens from occurring twice "
             "in a line. TrOCR splits Cyrillic into single letters or smaller pieces, so a block "
             "suppresses ordinary letter sequences; for Latin-script models it is untested."),
}


def repeat_block_size(value, default: int = 0) -> int:
    """Turn a form or CLI value into a valid no_repeat_ngram_size.

    Form values arrive as numbers, strings or NaN (an emptied browser number field).
    Anything that is not a non-negative number becomes `default`, i.e. off; a block
    must never be switched on by a malformed value.
    """
    try:
        n = float(str(value).strip()) if value is not None else float("nan")
    except ValueError:
        return default
    if n != n or n < 0 or n == float("inf"):   # NaN, negative, infinite
        return default
    return int(n)


class TrOCREngine(HTREngine):
    """TrOCR HTR engine plugin."""

    def __init__(self):
        self.model: Optional[TrOCRInference] = None
        self._config_widget: Optional[QWidget] = None
        self._current_model_path: Optional[str] = None  # Store loaded model path
        self._num_beams: int = 4  # Effective decoding beams (set in load_model for headless/batch)
        self._no_repeat_ngram_size: int = 0  # 0 = off; overrides the checkpoint's generation_config

        # Widget references (set when config widget is created)
        self._model_source_combo: Optional[QComboBox] = None
        self._local_model_combo: Optional[QComboBox] = None
        self._hf_preset_combo: Optional[QComboBox] = None
        self._hf_model_edit: Optional[QLineEdit] = None
        self._beam_spin: Optional[QSpinBox] = None
        self._repeat_spin: Optional[QSpinBox] = None
        self._normalize_check: Optional[QCheckBox] = None
        self._flip_rtl_check: Optional[QCheckBox] = None

    def get_name(self) -> str:
        return "TrOCR"

    def get_description(self) -> str:
        return "Transformer-based OCR optimized for handwritten manuscripts"

    def is_available(self) -> bool:
        return TROCR_AVAILABLE

    def get_unavailable_reason(self) -> str:
        if not TROCR_AVAILABLE:
            return "TrOCR inference module not available. Check that inference_page.py exists."
        return ""

    def get_config_widget(self) -> QWidget:
        """Create TrOCR configuration panel."""
        if self._config_widget is not None:
            return self._config_widget

        widget = QWidget()
        layout = QVBoxLayout()

        # Model source selection
        source_group = QGroupBox("Model Source")
        source_layout = QVBoxLayout()

        self._model_source_combo = QComboBox()
        self._model_source_combo.addItems(["Local Models", "HuggingFace Hub"])
        self._model_source_combo.currentTextChanged.connect(self._on_model_source_changed)
        source_layout.addWidget(self._model_source_combo)

        source_group.setLayout(source_layout)
        layout.addWidget(source_group)

        # Local models group
        self._local_group = QGroupBox("Local Model")
        local_layout = QVBoxLayout()

        self._local_model_combo = QComboBox()
        self._populate_local_models()
        local_layout.addWidget(QLabel("Model:"))
        local_layout.addWidget(self._local_model_combo)

        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_local_model)
        local_layout.addWidget(browse_btn)

        self._local_group.setLayout(local_layout)
        layout.addWidget(self._local_group)

        # HuggingFace models group
        self._hf_group = QGroupBox("HuggingFace Model")
        hf_layout = QVBoxLayout()

        # Predefined models dropdown
        hf_layout.addWidget(QLabel("Preset Models:"))
        self._hf_preset_combo = QComboBox()
        self._hf_preset_combo.addItems([
            "Custom (enter below)",
            "cyrillic-trocr/trocr-church-slavonic-handwritten",
            "cyrillic-trocr/trocr-ukrainian-handwritten",
            "achimrabus/trocr-glagolitic-handwritten",
            "kazars24/trocr-base-handwritten-ru",
            "Kansallisarkisto/cyrillic-htr-model",
            "dh-unibe/trocr-kurrent",
            "dh-unibe/trocr-kurrent-XVI-XVII",
            "microsoft/trocr-base-handwritten",
            "microsoft/trocr-large-handwritten",
            "microsoft/trocr-base-printed",
            "microsoft/trocr-large-printed"
        ])
        self._hf_preset_combo.currentTextChanged.connect(self._on_preset_changed)
        hf_layout.addWidget(self._hf_preset_combo)

        # Custom model ID entry
        hf_layout.addWidget(QLabel("Model ID:"))
        self._hf_model_edit = QLineEdit()
        self._hf_model_edit.setPlaceholderText("e.g., cyrillic-trocr/trocr-ukrainian-handwritten")
        self._hf_model_edit.setText("cyrillic-trocr/trocr-ukrainian-handwritten")
        hf_layout.addWidget(self._hf_model_edit)

        self._hf_group.setLayout(hf_layout)
        self._hf_group.setVisible(False)  # Hidden by default
        layout.addWidget(self._hf_group)

        # Inference settings
        settings_group = QGroupBox("Inference Settings")
        settings_layout = QVBoxLayout()

        # Beam search
        beam_layout = QHBoxLayout()
        beam_layout.addWidget(QLabel("Beam Search:"))
        self._beam_spin = QSpinBox()
        self._beam_spin.setRange(1, 10)
        self._beam_spin.setValue(4)
        self._beam_spin.setToolTip("Higher = better quality but slower (1 = greedy, 4 = recommended)")
        beam_layout.addWidget(self._beam_spin)
        beam_layout.addStretch()
        settings_layout.addLayout(beam_layout)

        # Repeat block: the same field the web form shows (REPEAT_BLOCK_FIELD)
        f = REPEAT_BLOCK_FIELD
        repeat_layout = QHBoxLayout()
        repeat_layout.addWidget(QLabel(f"{f['label']}:"))
        self._repeat_spin = QSpinBox()
        self._repeat_spin.setRange(f["min"], f["max"])
        self._repeat_spin.setValue(f["default"])
        self._repeat_spin.setSpecialValueText("off")   # shown for 0
        self._repeat_spin.setToolTip(f["hint"])
        repeat_layout.addWidget(self._repeat_spin)
        repeat_layout.addStretch()
        settings_layout.addLayout(repeat_layout)

        # Normalize background
        self._normalize_check = QCheckBox("Normalize Background")
        self._normalize_check.setToolTip("Apply CLAHE normalization (use if model was trained with it)")
        settings_layout.addWidget(self._normalize_check)

        self._flip_rtl_check = QCheckBox("RTL manuscript (flip line images)")
        self._flip_rtl_check.setToolTip("Flip line images horizontally for RTL scripts (Ottoman, Arabic, Hebrew)")
        settings_layout.addWidget(self._flip_rtl_check)

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        layout.addStretch()
        widget.setLayout(layout)

        self._config_widget = widget
        return widget

    def _populate_local_models(self):
        """Scan models directory for TrOCR checkpoints."""
        if self._local_model_combo is None:
            return

        self._local_model_combo.clear()

        models_dir = Path("models")
        if not models_dir.exists():
            self._local_model_combo.addItem("No models found")
            return

        # Find checkpoint directories
        checkpoints = []
        for model_dir in models_dir.iterdir():
            if not model_dir.is_dir():
                continue

            # Check if it's a TrOCR model (has pytorch_model.bin or model.safetensors)
            if (model_dir / "pytorch_model.bin").exists() or (model_dir / "model.safetensors").exists():
                checkpoints.append(str(model_dir))

            # Also check for checkpoint subdirectories
            for subdir in model_dir.glob("checkpoint-*"):
                if subdir.is_dir():
                    if (subdir / "pytorch_model.bin").exists() or (subdir / "model.safetensors").exists():
                        checkpoints.append(str(subdir))

        if checkpoints:
            self._local_model_combo.addItems(sorted(checkpoints))
        else:
            self._local_model_combo.addItem("No local models found")

    def _browse_local_model(self):
        """Open file dialog to select model directory."""
        directory = QFileDialog.getExistingDirectory(
            self._config_widget,
            "Select Model Directory",
            "models"
        )

        if directory:
            # Add to combo box if not already present
            if self._local_model_combo.findText(directory) == -1:
                self._local_model_combo.addItem(directory)
            self._local_model_combo.setCurrentText(directory)

    def _on_model_source_changed(self, source: str):
        """Toggle between local and HuggingFace model selection."""
        is_local = (source == "Local Models")
        self._local_group.setVisible(is_local)
        self._hf_group.setVisible(not is_local)

    def _on_preset_changed(self, preset: str):
        """Update model ID when preset is selected."""
        if preset != "Custom (enter below)":
            self._hf_model_edit.setText(preset)

    def get_config(self) -> Dict[str, Any]:
        """Extract configuration from widget controls."""
        if self._config_widget is None:
            return {}

        is_local = (self._model_source_combo.currentText() == "Local Models")

        return {
            "model_source": "local" if is_local else "huggingface",
            "model_path": self._local_model_combo.currentText() if is_local else self._hf_model_edit.text(),
            "beam_search": self._beam_spin.value(),
            "no_repeat_ngram_size": self._repeat_spin.value(),
            "normalize_background": self._normalize_check.isChecked(),
            "flip_rtl": self._flip_rtl_check.isChecked(),
        }

    def set_config(self, config: Dict[str, Any]):
        """Restore configuration to widget controls."""
        if self._config_widget is None:
            return

        model_source = config.get("model_source", "local")
        self._model_source_combo.setCurrentText("Local Models" if model_source == "local" else "HuggingFace Hub")

        model_path = config.get("model_path", "")
        if model_source == "local":
            idx = self._local_model_combo.findText(model_path)
            if idx >= 0:
                self._local_model_combo.setCurrentIndex(idx)
        else:
            self._hf_model_edit.setText(model_path)

        self._beam_spin.setValue(config.get("beam_search", 4))
        if self._repeat_spin:
            self._repeat_spin.setValue(repeat_block_size(
                config.get("no_repeat_ngram_size", REPEAT_BLOCK_FIELD["default"])))
        self._normalize_check.setChecked(config.get("normalize_background", False))
        if self._flip_rtl_check:
            self._flip_rtl_check.setChecked(config.get("flip_rtl", False))

    def load_model(self, config: Dict[str, Any]) -> bool:
        """Load TrOCR model."""
        try:
            model_path = config.get("model_path", "")
            if not model_path or model_path == "No local models found" or model_path == "No models found":
                return False

            normalize = config.get("normalize_background", False)
            flip_rtl = config.get("flip_rtl", False)
            model_source = config.get("model_source", "local")
            is_hf = (model_source == "huggingface")

            # Capture effective decoding beams from CLI/batch config so that
            # transcribe_line() uses it in headless mode (where get_config()
            # returns {} because there is no Qt widget). Accept both keys:
            # 'beam_search' (GUI) and 'num_beams' (CLI / batch_processing).
            self._num_beams = int(config.get("beam_search", config.get("num_beams", 4)))
            self._no_repeat_ngram_size = repeat_block_size(config.get("no_repeat_ngram_size", 0))
            print(f"TrOCR decoding: num_beams={self._num_beams} "
                  f"({'greedy' if self._num_beams <= 1 else 'beam search'}), "
                  f"no_repeat_ngram_size={self._no_repeat_ngram_size}")

            self.model = TrOCRInference(
                model_path=model_path,
                normalize_bg=normalize,
                flip_rtl=flip_rtl,
                is_huggingface=is_hf,
                processor_subfolder=config.get("processor_subfolder")
            )

            # Store the model path for metadata
            self._current_model_path = model_path

            return True

        except Exception as e:
            print(f"Error loading TrOCR model: {e}")
            self.model = None
            self._current_model_path = None
            return False

    def unload_model(self):
        """Unload model from memory."""
        if self.model is not None:
            del self.model
            self.model = None
            self._current_model_path = None

            # Free GPU memory
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def get_model_files(self):
        """Weights and model config of the checkpoint directory or the cached
        Hub snapshot (the processor/tokenizer files are not included)."""
        path = getattr(self, "_current_model_path", None)
        return hf_model_files(path) if self.model is not None and path else None

    def transcribe_line(self, image: np.ndarray, config: Optional[Dict[str, Any]] = None) -> TranscriptionResult:
        """Transcribe a line image with TrOCR."""
        if self.model is None:
            return TranscriptionResult(text="[Model not loaded]", confidence=0.0)

        # Use provided config or fall back to current config
        if config is None:
            config = self.get_config()

        # Prefer an explicit per-call value (GUI passes 'beam_search', CLI may
        # pass 'num_beams'); otherwise use the value captured at load_model time.
        # NOTE: in headless/batch mode config is {} (no Qt widget), so without
        # the self._num_beams fallback this silently defaulted to 4 and ignored
        # the CLI --num-beams entirely.
        beam_search = config.get("beam_search", config.get("num_beams", self._num_beams))
        no_repeat = (repeat_block_size(config["no_repeat_ngram_size"])
                     if "no_repeat_ngram_size" in config else self._no_repeat_ngram_size)

        try:
            # TrOCRInference expects PIL Image, convert from numpy
            from PIL import Image
            pil_image = Image.fromarray(image)

            text, confidence, token_confidences = self.model.transcribe_line(
                pil_image, num_beams=beam_search, return_confidence=True,
                no_repeat_ngram_size=no_repeat)

            # Build metadata with model information
            metadata = {
                "beam_search": beam_search,
                "no_repeat_ngram_size": no_repeat,
                "engine": "TrOCR"
            }

            # Add model path if available
            if self._current_model_path:
                metadata["model"] = self._current_model_path

            # Honest confidence: geometric mean of the generated tokens'
            # probabilities (beam-safe, see TrOCRInference.transcribe_line).
            # min_token_prob flags the weakest spot in the line — a low value
            # means the model was unsure somewhere even if the mean looks fine.
            # None (not 1.0) when no scores are available, so the UI shows
            # "no confidence" instead of a fake 100%.
            if token_confidences:
                metadata["min_token_prob"] = round(min(token_confidences), 4)
                metadata["num_tokens"] = len(token_confidences)

            return TranscriptionResult(
                text=text,
                confidence=confidence,
                metadata=metadata
            )

        except Exception as e:
            print(f"Error in TrOCR transcription: {e}")
            return TranscriptionResult(text=f"[Error: {e}]", confidence=0.0)

    def get_capabilities(self) -> Dict[str, bool]:
        """TrOCR capabilities."""
        return {
            "batch_processing": False,  # Could be implemented in future
            "confidence_scores": True,  # geometric mean of per-token probabilities (beam-safe)
            "beam_search": True,
            "language_model": False,  # Implicit in decoder, not explicit LM
            "preprocessing": True,  # Has built-in normalization
        }
