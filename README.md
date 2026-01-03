# Automated Lecture Speech Analysis System

An AI-based system to evaluate teachers' verbal communication skills from lecture videos/audio files. This system provides objective analysis of speech quality, fluency, vocabulary, coherence, and content quality.

## Features

- **Speech-to-Text Transcription**: Uses OpenAI's Whisper model for robust, accurate transcription
- **Speech Quality Metrics**: Extracts speaking rate, pause analysis, and clarity measurements
- **NLP Analysis**: 
  - Fluency assessment (sentence structure, filler words)
  - Vocabulary richness and lexical diversity
  - Sentence coherence and transition word usage
  - Content quality evaluation
- **Objective Scoring**: Generates scores (0-100) for multiple communication dimensions
- **Structured Feedback**: Provides actionable recommendations for improvement

## Installation

### Prerequisites

1. **Python 3.8+** is required
2. **FFmpeg** must be installed on your system:
   - Windows: Download from [ffmpeg.org](https://ffmpeg.org/download.html) or use `choco install ffmpeg`
   - macOS: `brew install ffmpeg`
   - Linux: `sudo apt-get install ffmpeg`

### Setup

1. Clone or download this repository

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) For better performance, install PyTorch with CUDA support if you have a GPU:
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU only
pip install torch torchvision torchaudio
```

## Usage

### Command Line

```bash
python lecture_analyzer.py <audio_file_path> [model_size]
```

**Arguments:**
- `audio_file_path`: Path to your audio or video file (supports MP3, WAV, MP4, AVI, etc.)
- `model_size`: (Optional) Whisper model size - `tiny`, `base`, `small`, `medium`, or `large` (default: `base`)

**Example:**
```bash
python lecture_analyzer.py lecture.mp4 base
python lecture_analyzer.py recording.wav small
```

### Python API

```python
from lecture_analyzer import LectureAnalyzer

# Initialize analyzer
analyzer = LectureAnalyzer(model_size="base")

# Analyze a lecture
report = analyzer.analyze_lecture("path/to/lecture.mp4")

# Print summary
analyzer.print_summary(report)

# Save detailed report
analyzer.save_report(report, "my_report.json")
```

## Model Sizes

Choose the Whisper model size based on your needs:

- **tiny**: Fastest, least accurate (~39M parameters)
- **base**: Good balance (default, ~74M parameters)
- **small**: Better accuracy (~244M parameters)
- **medium**: High accuracy (~769M parameters)
- **large**: Best accuracy, slowest (~1550M parameters)

## Output

The system generates:

1. **Console Summary**: Real-time analysis summary with scores and feedback
2. **JSON Report**: Detailed report file with all metrics, transcription, and analysis

### Report Structure

```json
{
  "timestamp": "2025-12-XX...",
  "audio_file": "lecture.mp4",
  "transcription": "Full transcribed text...",
  "language": "en",
  "speech_metrics": {
    "speaking_rate_wpm": 165.5,
    "pause_ratio": 0.15,
    "clarity_score": 0.92,
    ...
  },
  "nlp_features": {
    "vocabulary_richness": 0.45,
    "fluency": {...},
    "coherence": {...},
    "content_quality": {...}
  },
  "scores": {
    "overall_score": 85.3,
    "speaking_rate_score": 90.0,
    "fluency_score": 88.5,
    ...
  },
  "feedback": [
    "✅ Speaking rate is appropriate...",
    "⚠️ Consider adding more strategic pauses...",
    ...
  ]
}
```

## Scoring Dimensions

The system evaluates 7 key dimensions:

1. **Speaking Rate** (15%): Optimal range 150-180 words per minute
2. **Pause Management** (15%): Strategic use of pauses (10-20% of speaking time)
3. **Clarity** (15%): Speech clarity and articulation quality
4. **Vocabulary** (15%): Lexical diversity and richness
5. **Fluency** (20%): Sentence structure and filler word usage
6. **Coherence** (10%): Logical flow and transition word usage
7. **Content Quality** (10%): Technical vocabulary, engagement, and repetition

## Supported Audio/Video Formats

- Audio: MP3, WAV, FLAC, M4A, OGG
- Video: MP4, AVI, MKV, MOV, WebM

Any format supported by FFmpeg can be processed.

## Performance Tips

- Use `tiny` or `base` models for faster processing
- Use `small`, `medium`, or `large` for better accuracy
- GPU acceleration significantly speeds up transcription
- For long lectures (>30 min), consider using `small` or larger models

## Troubleshooting

### FFmpeg not found
- Ensure FFmpeg is installed and in your system PATH
- Test with: `ffmpeg -version`

### Out of memory errors
- Use a smaller Whisper model (`tiny` or `base`)
- Process shorter audio segments

### Slow transcription
- Use GPU if available
- Use smaller model sizes
- Consider processing in chunks for very long lectures

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

- Built with [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- Uses [librosa](https://librosa.org/) for audio analysis
- NLP analysis powered by standard Python libraries

