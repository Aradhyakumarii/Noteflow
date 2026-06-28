"""Whisper-based audio transcription."""

from pathlib import Path

import whisper

from config_backend import settings
from models_backend import Transcript, TranscriptSegment


class WhisperTranscriber:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.whisper_model
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = whisper.load_model(self.model_name)
        return self._model

    def transcribe(self, audio_path: Path, title: str | None = None) -> Transcript:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        result = self.model.transcribe(str(audio_path), verbose=False)
        segments = [
            TranscriptSegment(
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
            )
            for seg in result.get("segments", [])
        ]

        transcript_id = audio_path.stem
        return Transcript(
            id=transcript_id,
            title=title or transcript_id.replace("_", " ").title(),
            source_file=str(audio_path),
            duration_seconds=segments[-1].end if segments else None,
            full_text=result["text"].strip(),
            segments=segments,
            metadata={"language": result.get("language", "en"), "whisper_model": self.model_name},
        )

    def transcribe_text_file(self, text_path: Path, title: str | None = None) -> Transcript:
        """Load pre-existing transcript text (useful for testing without audio)."""
        text_path = Path(text_path)
        content = text_path.read_text(encoding="utf-8").strip()
        transcript_id = text_path.stem.replace("_sample", "")
        return Transcript(
            id=transcript_id,
            title=title or transcript_id.replace("_", " ").title(),
            source_file=str(text_path),
            full_text=content,
            metadata={"source": "text_file"},
        )
