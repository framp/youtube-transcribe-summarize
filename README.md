# YouTube Transcribe & Summarize

A Python application that downloads YouTube video transcripts using yt-dlp and summarizes them using a local LLM (Large Language Model).

## Features

- Downloads YouTube video transcripts automatically
- Uses local LLM models for privacy and offline processing
- Supports Qwen models by default (configurable)
- Outputs both transcript and summary to separate files
- GPU acceleration support when available

## Installation

Using uv (recommended):

```bash
uv add youtube-transcribe-summarize
```

Or install from source:

```bash
git clone <repository>
cd youtube-transcribe-summarize
uv sync
```

## Requirements

- Python 3.8+
- yt-dlp (for downloading transcripts)
- PyTorch (for running local LLM)
- Transformers library
- CUDA-compatible GPU (optional, for faster processing)

## Usage

Basic usage:

```bash
python youtube_transcribe_summarize.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

### Command Line Options

- `url` - YouTube video URL (required)
- `--model MODEL_NAME` - Local LLM model to use (default: Qwen/Qwen2.5-3B-Instruct)
- `--output-dir DIR` - Output directory for files (default: ./output)
- `--transcript-only` - Only download transcript, skip summarization
- `--max-length TOKENS` - Maximum length of summary in tokens (default: 512)

### Examples

Download transcript and generate summary:
```bash
python youtube_transcribe_summarize.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

Use a different model:
```bash
python youtube_transcribe_summarize.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --model "microsoft/DialoGPT-medium"
```

Only download transcript:
```bash
python youtube_transcribe_summarize.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --transcript-only
```

Custom output directory:
```bash
python youtube_transcribe_summarize.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --output-dir "./my_summaries"
```

## Output Files

The application creates two files in the output directory:

1. `{video_title}_transcript.txt` - Full transcript text
2. `{video_title}_summary.txt` - AI-generated summary

## Supported Models

The application uses Hugging Face transformers and supports various models:

- Qwen/Qwen2.5-3B-Instruct (default)
- microsoft/DialoGPT-medium
- facebook/opt-1.3b
- Any compatible Hugging Face model

## Hardware Requirements

- **CPU**: Any modern CPU (ARM64 and x86_64 supported)
- **RAM**: Minimum 8GB, 16GB+ recommended for larger models
- **GPU**: Optional but recommended for faster processing (CUDA-compatible)
- **Storage**: Models can be 2-7GB each (cached locally)

## Troubleshooting

### Common Issues

1. **yt-dlp not found**: Install yt-dlp separately or ensure it's in your PATH
2. **CUDA out of memory**: Use a smaller model or add `--device cpu`
3. **No transcript available**: Some videos don't have transcripts available
4. **Model download fails**: Check internet connection and Hugging Face access

### Performance Tips

- Use GPU when available for faster processing
- Smaller models (1-3B parameters) are faster but less accurate
- Larger models (7B+) provide better summaries but require more resources

## License

MIT License - see LICENSE file for details.