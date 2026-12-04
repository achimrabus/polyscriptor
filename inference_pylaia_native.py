"""
Native PyLaia Inference (No WSL)

This module provides inference for PyLaia CRNN models trained with train_pylaia.py.
It loads the PyTorch checkpoint directly and runs inference natively on Linux.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Optional, List
from PIL import Image
import torchvision.transforms as transforms
import logging
import json
import os

logger = logging.getLogger(__name__)


class CRNN(nn.Module):
    """
    CRNN architecture (same as train_pylaia.py).
    """

    def __init__(
        self,
        img_height: int = 128,
        num_channels: int = 1,
        num_classes: int = 100,
        cnn_filters: List[int] = [12, 24, 48, 48],
        cnn_poolsize: List[int] = [2, 2, 0, 2],
        rnn_hidden: int = 256,
        rnn_layers: int = 3,
        dropout: float = 0.5
    ):
        super(CRNN, self).__init__()

        self.img_height = img_height
        self.num_classes = num_classes
        self.cnn_poolsize = cnn_poolsize

        # CNN layers
        cnn_layers = []
        in_channels = num_channels

        for i, out_channels in enumerate(cnn_filters):
            cnn_layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, dilation=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True)
            ])

            if cnn_poolsize[i] > 0:
                cnn_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

            in_channels = out_channels

        self.cnn = nn.Sequential(*cnn_layers)

        # Calculate RNN input size
        num_pools = sum(1 for p in cnn_poolsize if p > 0)
        cnn_output_height = img_height // (2 ** num_pools)
        rnn_input_size = cnn_filters[-1] * cnn_output_height

        # Bidirectional LSTM
        self.rnn = nn.LSTM(
            input_size=rnn_input_size,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            dropout=dropout if rnn_layers > 1 else 0,
            bidirectional=True,
            batch_first=False
        )

        self.lin_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        """
        Args:
            x: [batch, channels, height, width]

        Returns:
            log_probs: [width, batch, num_classes]
        """
        # CNN
        conv = self.cnn(x)

        # Reshape for RNN
        batch, channels, height, width = conv.size()
        conv = conv.permute(3, 0, 1, 2)  # [width, batch, channels, height]
        conv = conv.reshape(width, batch, channels * height)

        # RNN
        rnn_out, _ = self.rnn(conv)
        rnn_out = self.lin_dropout(rnn_out)

        # Output projection
        output = self.fc(rnn_out)

        # Log softmax for CTC
        log_probs = torch.nn.functional.log_softmax(output, dim=2)

        return log_probs


class PyLaiaInference:
    """
    Native PyLaia inference (no WSL dependency).
    Loads PyTorch checkpoint directly and runs inference on Linux.
    """

    def __init__(self, checkpoint_path: str, syms_path: str = None, enable_spaces: bool = True,
                 device: str = None):
        """
        Initialize PyLaia inference.

        Args:
            checkpoint_path: Path to .ckpt checkpoint file
            syms_path: Path to symbols file. If None, will look in data directory.
            enable_spaces: If True, convert <space> tokens to actual spaces. If False, keep as <space>.
            device: torch device, e.g. "cuda:2" or "cpu". Defaults to cuda:0 when a GPU is
                present, which is what every caller got before this parameter existed. On a
                multi-GPU box that default is a trap: four readers started with four
                different --device flags all loaded here and queued on the same card,
                turning a four-way split into a four-way wait.
        """
        self.enable_spaces = enable_spaces
        self.requested_device = device
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Find symbols file
        if syms_path is None:
            # First: look alongside the checkpoint for symbols.txt or syms.txt
            model_dir = self.checkpoint_path.parent
            for _candidate in ("symbols.txt", "syms.txt"):
                _candidate_path = model_dir / _candidate
                if _candidate_path.exists():
                    syms_path = _candidate_path
                    logger.info(f"Found symbols file alongside checkpoint: {syms_path}")
                    break
        if syms_path is None:
            # Last-resort fallback
            syms_path = Path("data/pylaia_glagolitic/syms.txt")

        self.syms_path = Path(syms_path)
        if not self.syms_path.exists():
            raise FileNotFoundError(f"Symbols file not found: {syms_path}")

        # Load symbols (handle both list and KALDI formats)
        # CRITICAL: Use rstrip('\n\r') not strip() to preserve leading/trailing whitespace in symbols (e.g., TAB)
        with open(self.syms_path, 'r', encoding='utf-8') as f:
            symbols_raw = [line.rstrip('\n\r') for line in f if line.rstrip('\n\r')]

        # Auto-detect format: KALDI format has "symbol index" pairs
        if symbols_raw and ' ' in symbols_raw[0]:
            parts = symbols_raw[0].split()
            if len(parts) == 2 and parts[1].isdigit():
                # KALDI format: "symbol index"
                # Parse carefully to handle whitespace symbols (e.g., TAB at index 131)
                self.symbols = []
                for line in symbols_raw:
                    # Get the last token (index)
                    idx_str = line.split()[-1]
                    if not idx_str.isdigit():
                        continue
                    # Symbol is everything before the last space + index
                    symbol = line[:line.rfind(' ' + idx_str)]
                    self.symbols.append(symbol)
                logger.info(f"Detected KALDI format vocabulary")
            else:
                # List format (one symbol per line)
                self.symbols = symbols_raw
        else:
            # List format (one symbol per line)
            self.symbols = symbols_raw

        # Remove <ctc> token if present (CTC blank is handled separately as index 0)
        if self.symbols and self.symbols[0] == '<ctc>':
            self.symbols = self.symbols[1:]
            logger.info(f"Removed <ctc> token from vocabulary (using index 0 for CTC blank)")

        # Create char-to-index mapping (0 reserved for CTC blank)
        self.char2idx = {char: idx + 1 for idx, char in enumerate(self.symbols)}
        self.idx2char = {idx: char for char, idx in self.char2idx.items()}
        self.idx2char[0] = ''  # CTC blank

        # Map <SPACE> or <space> to actual space (if enabled)
        if self.enable_spaces:
            if '<SPACE>' in self.char2idx:
                space_idx = self.char2idx['<SPACE>']
                self.idx2char[space_idx] = ' '
            elif '<space>' in self.char2idx:
                space_idx = self.char2idx['<space>']
                self.idx2char[space_idx] = ' '

        # Load checkpoint
        logger.info(f"Loading PyLaia checkpoint: {checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)

        # CRITICAL: If checkpoint has idx2char, use it instead of vocabulary file
        # This handles models trained with different vocabulary parsing (strip vs rstrip)
        if 'idx2char' in checkpoint:
            logger.info(f"Using idx2char from checkpoint ({len(checkpoint['idx2char'])} characters)")
            self.idx2char = checkpoint['idx2char']
            self.char2idx = checkpoint.get('char2idx', {char: idx for idx, char in self.idx2char.items()})
            # Still apply enable_spaces setting
            if self.enable_spaces:
                for idx, char in list(self.idx2char.items()):
                    if char == '<SPACE>' or char == '<space>':
                        self.idx2char[idx] = ' '

        # Extract model state dict from checkpoint
        # train_pylaia.py saves checkpoints with 'model_state_dict' key
        state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))

        # Infer number of classes from checkpoint (fc.weight shape is [num_classes, rnn_hidden*2])
        fc_weight_shape = state_dict['fc.weight'].shape
        num_classes = fc_weight_shape[0]

        logger.info(f"Inferred {num_classes} output classes from checkpoint")
        logger.info(f"Vocabulary has {len(self.symbols)} symbols (+ 1 blank = {len(self.symbols)+1} expected)")

        # Initialize model
        self.model = CRNN(
            img_height=128,
            num_channels=1,
            num_classes=num_classes,
            cnn_filters=[12, 24, 48, 48],
            cnn_poolsize=[2, 2, 0, 2],
            rnn_hidden=256,
            rnn_layers=3,
            dropout=0.5
        )

        # Load weights
        self.model.load_state_dict(state_dict, strict=True)

        # Set device
        self.device = torch.device(
            self.requested_device if self.requested_device
            else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = self.model.to(self.device)
        self.model.eval()

        # Image preprocessing (same as training)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        logger.info(f"Loaded PyLaia model with {num_classes} output classes")
        logger.info(f"Using device: {self.device}")

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """
        Preprocess image for inference.

        Args:
            image: PIL Image (RGB or grayscale)

        Returns:
            Preprocessed tensor [1, 1, height, width]
        """
        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')

        # Resize to target height (128) while preserving aspect ratio
        target_height = 128
        aspect_ratio = image.width / image.height
        new_width = int(target_height * aspect_ratio)
        image = image.resize((new_width, target_height), Image.LANCZOS)

        # Apply transforms
        img_tensor = self.transform(image)  # [1, height, width]
        img_tensor = img_tensor.unsqueeze(0)  # [1, 1, height, width]

        return img_tensor

    def decode_ctc(self, log_probs: torch.Tensor) -> Tuple[str, float]:
        """
        Decode CTC output using greedy decoding.

        Args:
            log_probs: [seq_len, 1, num_classes]

        Returns:
            Tuple of (decoded_text, confidence)
        """
        # Get most likely class at each time step
        probs = torch.exp(log_probs)
        _, pred_indices = torch.max(probs, dim=2)  # [seq_len, 1]
        pred_indices = pred_indices.squeeze(1).cpu().numpy()  # [seq_len]

        # CTC greedy decoding: remove consecutive duplicates and blanks
        decoded_chars = []
        prev_idx = -1
        confidences = []

        for t, idx in enumerate(pred_indices):
            if idx != 0 and idx != prev_idx:  # Not blank and not duplicate
                char = self.idx2char.get(idx, '')
                if char:
                    decoded_chars.append(char)
                    # Get confidence for this character
                    char_conf = probs[t, 0, idx].item()
                    confidences.append(char_conf)
            prev_idx = idx

        # Join characters
        text = ''.join(decoded_chars)

        # Average confidence
        confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return text, confidence

    def transcribe(self, image: Image.Image) -> Tuple[str, float]:
        """
        Transcribe a single line image.

        Args:
            image: PIL Image of text line

        Returns:
            Tuple of (transcription_text, confidence_score). On failure ("", 0.0)
            and the reason in self.last_error (None after a successful read).
        """
        self.last_error = None
        try:
            # Preprocess
            img_tensor = self.preprocess_image(image).to(self.device)

            # Forward pass
            with torch.no_grad():
                log_probs = self.model(img_tensor)  # [width, 1, num_classes]

            # Decode
            text, confidence = self.decode_ctc(log_probs)

            return text, confidence

        except Exception as e:
            logger.error(f"Error during PyLaia inference: {e}")
            import traceback
            traceback.print_exc()
            self.last_error = f"{type(e).__name__}: {e}"
            return "", 0.0


# Model registry (updated for trained models)
#
# Entries with a ``repo_id`` are published on Hugging Face: the local files are used
# when present, otherwise best_model.pt and symbols.txt are downloaded from the repo
# on first load (override the file names with ``hf_checkpoint`` / ``hf_syms``).
# Entries without a ``repo_id`` only exist where their files exist; the preset
# lists hide them elsewhere (see ``preset_source``).
PYLAIA_MODELS = {
    "Church Slavonic (2.89% CER)": {
        "checkpoint": "models/pylaia_church_slavonic_20251103_222215/best_model.pt",
        "syms": "models/pylaia_church_slavonic_20251103_222215/symbols.txt",
        "description": "PyLaia CRNN - Church Slavonic manuscript (2.89% CER)",
        "repo_id": "achimrabus/crnn-ctc-church-slavonic"
    },
    "Prosta Mova (3.77% CER)": {
        "checkpoint": "models/pylaia_prosta_mova_v4_20251121_155322/best_model.pt",
        "syms": "models/pylaia_prosta_mova_v4_20251121_155322/symbols.txt",
        "description": "PyLaia CRNN - Prosta Mova (3.77% CER)",
        "repo_id": "achimrabus/crnn-ctc-prosta-mova"
    },
    "Glagolitic (5.33% CER)": {
        "checkpoint": "models/pylaia_glagolitic_with_spaces_20251102_182103/best_model.pt",
        "syms": "data/pylaia_glagolitic/syms.txt",
        "description": "PyLaia CRNN - Glagolitic manuscript (76 symbols, 5.33% CER)",
        "repo_id": "achimrabus/crnn-ctc-glagolitic"
    },
    "Ukrainian (4.76% CER)": {
        "checkpoint": "models/pylaia_ukrainian_v2c_20251124_180634/best_model.pt",
        "syms": "models/pylaia_ukrainian_v2c_20251124_180634/symbols.txt",
        "description": "PyLaia CRNN - Ukrainian manuscript (4.76% CER)",
        "repo_id": "achimrabus/crnn-ctc-ukrainian"
    },
    "Russian (6.92% CER)": {
        "checkpoint": "models/pylaia_russian_generic_20260806_123328/best_model.pt",
        "syms": "models/pylaia_russian_generic_20260806_123328/symbols.txt",
        "description": "PyLaia CRNN - Russian handwriting and print, 18th-20th c. (246 symbols, 6.92% CER)",
        "repo_id": "achimrabus/crnn-ctc-russian"
    },
    "Ukrainian (13.53% CER - OLD)": {
        "checkpoint": "models/pylaia_ukrainian_retrain_20251102_213431/best_model.pt",
        "syms": "models/pylaia_ukrainian_retrain_20251102_213431/symbols.txt",
        "description": "PyLaia CRNN - Ukrainian manuscript (180 symbols, 13.53% CER)"
    },
    "Glagolitic (old)": {
        "checkpoint": "models/pylaia_glagolitic_single_gpu/best_model.pt",
        "syms": "models/pylaia_glagolitic_single_gpu/symbols.txt",
        "description": "PyLaia model - old Glagolitic training (no spaces)"
    }
}


_REPO_ROOT = Path(__file__).resolve().parent


def _local_file(path) -> Optional[Path]:
    """Find a registry path on disk: absolute, relative to the working directory,
    or relative to the repository root (the server is not always started there)."""
    if not path:
        return None
    p = Path(path)
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, _REPO_ROOT / p]
    return next((c for c in candidates if c.is_file()), None)


def preset_source(info) -> Optional[str]:
    """Where a preset's model comes from: "local", "hf" (Hugging Face download),
    or None when it cannot be loaded on this machine."""
    if isinstance(info, str):
        return "local" if _local_file(info) else None
    if _local_file(info.get("checkpoint", info.get("path"))):
        return "local"
    if info.get("repo_id"):
        return "hf"
    return None


def _scan_pylaia_models(models_dir: str = "models") -> None:
    """Scan models/ for CRNN-CTC checkpoints not already in PYLAIA_MODELS.

    Any subdirectory containing best_model.pt that isn't already registered
    is added automatically, using its folder name as the display key.
    A co-located symbols.txt or syms.txt is used as the symbols file.
    This lets users drop a trained model into models/ without editing the registry.
    """
    models_path = Path(models_dir)
    if not models_path.is_dir():
        return

    # Compare resolved files: the web server scans with an absolute path while the
    # registry holds paths relative to the repository root
    registered = set()
    for info in PYLAIA_MODELS.values():
        path = info if isinstance(info, str) else info.get("checkpoint", info.get("path"))
        local = _local_file(path)
        if local is not None:
            registered.add(local.resolve())

    for checkpoint in sorted(models_path.glob("*/best_model.pt")):
        checkpoint_str = str(checkpoint)
        if checkpoint.resolve() in registered:
            continue
        model_dir = checkpoint.parent
        folder_name = model_dir.name
        if folder_name in PYLAIA_MODELS:
            continue
        syms_path = None
        for candidate in ("symbols.txt", "syms.txt"):
            candidate_path = model_dir / candidate
            if candidate_path.exists():
                syms_path = str(candidate_path)
                break
        PYLAIA_MODELS[folder_name] = {
            "checkpoint": checkpoint_str,
            "syms": syms_path,
            "description": f"CRNN-CTC model (auto-discovered): {folder_name}",
        }
        logger.debug(f"Auto-discovered CRNN-CTC model: {folder_name}")


def _populate_pylaia_models() -> None:
    """Let an optional runtime profile define presets, else scan local models/.

    A deployment profile (POLYSCRIPTOR_PROFILE) may replace the preset registry
    and return True to claim the full set, in which case the local model scan is
    skipped.
    """
    from htr_engine_base import load_runtime_profile
    profile = load_runtime_profile()
    if profile is not None and hasattr(profile, "register_pylaia_models"):
        if profile.register_pylaia_models(PYLAIA_MODELS):
            return
    _scan_pylaia_models()


_populate_pylaia_models()
