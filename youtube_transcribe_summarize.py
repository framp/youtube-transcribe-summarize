#!/usr/bin/env python3
"""
YouTube Video Transcript Downloader and Summarizer

Downloads YouTube video transcripts using yt-dlp and summarizes them using a local LLM.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from llm import generate_response


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Download YouTube video transcript and summarize using local LLM"
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "--model", 
        default="Qwen/Qwen3-4B", #"ibm-granite/granite-4.0-tiny-preview",
        help="Local LLM model to use for summarization (default: Qwen/Qwen2.5-3B-Instruct)"
    )
    parser.add_argument(
        "--output-dir", 
        default="./output",
        help="Output directory for transcript and summary files (default: ./output)"
    )
    parser.add_argument(
        "--transcript-only",
        action="store_true",
        help="Only download transcript, skip summarization"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum length of summary (default: 512 tokens)"
    )
    return parser.parse_args()


def download_transcript(url: str, output_dir: str) -> Optional[str]:
    """
    Download transcript using yt-dlp.
    
    Args:
        url: YouTube video URL
        output_dir: Directory to save transcript
        
    Returns:
        Path to downloaded transcript file or None if failed
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Use yt-dlp to download transcript in SRT format
        cmd = [
            "yt-dlp",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs", "en",
            "--sub-format", "srt",
            "--skip-download",
            "--output", os.path.join(output_dir, "%(title)s.%(ext)s"),
            url
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        # Find the downloaded subtitle file
        for file in os.listdir(output_dir):
            if file.endswith(".en.srt"):
                return os.path.join(output_dir, file)
                
        print("No English transcript found")
        return None
        
    except subprocess.CalledProcessError as e:
        print(f"Error downloading transcript: {e}")
        print(f"yt-dlp output: {e.stdout}")
        print(f"yt-dlp error: {e.stderr}")
        return None


def parse_srt_transcript(srt_file: str) -> str:
    """
    Parse SRT transcript file and extract clean text content only.
    
    Args:
        srt_file: Path to SRT file
        
    Returns:
        Clean transcript text without timing codes or formatting
    """
    try:
        import re
        
        with open(srt_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split content into blocks (separated by double newlines)
        blocks = content.split('\n\n')
        
        transcript_lines = []
        
        for block in blocks:
            lines = block.strip().split('\n')
            if len(lines) >= 3:  # SRT format: number, timestamp, text
                # Skip the first two lines (number and timestamp)
                # Join all remaining lines as text content
                text_lines = lines[2:]
                text = ' '.join(text_lines).strip()
                
                if text:
                    # Remove any remaining HTML-like tags
                    text = re.sub(r'<[^>]+>', '', text)
                    # Clean up extra whitespace
                    text = re.sub(r'\s+', ' ', text)
                    transcript_lines.append(text)
        
        # Join all text
        full_text = ' '.join(transcript_lines)
        
        # Clean up punctuation and spacing
        full_text = re.sub(r'\s+', ' ', full_text)  # Multiple spaces to single
        full_text = re.sub(r'\s*([,.!?;:])\s*', r'\1 ', full_text)  # Fix punctuation spacing
        
        return full_text.strip()
        
    except Exception as e:
        print(f"Error parsing SRT file: {e}")
        return ""




def summarize_transcript(transcript: str, model_name: str, max_length: int = 512) -> str:
    """
    Summarize the transcript using the local LLM via llm.py.
    
    Args:
        transcript: The transcript text to summarize
        model_name: Name of the model to use
        max_length: Maximum length of summary
        
    Returns:
        Summary text
    """
    try:
        # Truncate transcript if too long (keep first ~6000 characters for context)
        if len(transcript) > 6000:
            transcript = transcript[:6000] + "..."
            print(f"Transcript truncated to 6000 characters for processing")
        
        print(f"Using model: {model_name}")
        print(f"Transcript length: {len(transcript)} characters")
        
        # Prepare messages for chat format
        messages = [
            {
                "role": "user", 
                "content": f"Please provide a concise summary of this YouTube video transcript in 3-5 bullet points:\n\n{transcript}"
            }
        ]
        
        print("Generating summary...")
        
        # Generate summary using llm.py
        thinking_content, summary = generate_response(
            messages, 
            model_name=model_name,
            enable_thinking=False,
            max_new_tokens=max_length
        )
        
        print(f"Generated summary length: {len(summary)} characters")
        print(f"Summary preview: {summary[:200]}...")
        
        if not summary.strip():
            summary = "Unable to generate summary - empty response from model"
            
        return summary.strip()
        
    except Exception as e:
        print(f"Error during summarization: {e}")
        import traceback
        traceback.print_exc()
        return f"Error generating summary: {str(e)}"


def save_files(transcript: str, summary: str, output_dir: str, video_title: str):
    """
    Save transcript and summary to separate files.
    
    Args:
        transcript: The transcript content
        summary: The summary content
        output_dir: Output directory
        video_title: Video title for filename
    """
    try:
        # Clean video title for filename
        safe_title = "".join(c for c in video_title if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_title = safe_title.replace(' ', '_')
        
        # Save transcript
        transcript_file = os.path.join(output_dir, f"{safe_title}_transcript.txt")
        with open(transcript_file, 'w', encoding='utf-8') as f:
            f.write(transcript)
        print(f"Transcript saved to: {transcript_file}")
        
        # Save summary
        summary_file = os.path.join(output_dir, f"{safe_title}_summary.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(summary)
        print(f"Summary saved to: {summary_file}")
        
    except Exception as e:
        print(f"Error saving files: {e}")


def main():
    """Main function."""
    args = parse_arguments()
    
    print(f"Processing video: {args.url}")
    
    # Download transcript
    print("Downloading transcript...")
    transcript_file = download_transcript(args.url, args.output_dir)
    
    if not transcript_file:
        print("Failed to download transcript")
        sys.exit(1)
    
    # Parse transcript
    print("Parsing transcript...")
    transcript_text = parse_srt_transcript(transcript_file)
    
    if not transcript_text:
        print("Failed to parse transcript")
        sys.exit(1)
    
    # Get video title from filename
    video_title = os.path.basename(transcript_file).replace('.en.vtt', '')
    
    if args.transcript_only:
        # Save only transcript
        transcript_output = os.path.join(args.output_dir, f"{video_title}_transcript.txt")
        with open(transcript_output, 'w', encoding='utf-8') as f:
            f.write(transcript_text)
        print(f"Transcript saved to: {transcript_output}")
        
        # Clean up VTT file
        os.remove(transcript_file)
        return
    
    # Generate summary
    print("Generating summary...")
    summary = summarize_transcript(transcript_text, args.model, args.max_length)
    
    # Save both files
    save_files(transcript_text, summary, args.output_dir, video_title)
    
    # Clean up VTT file
    os.remove(transcript_file)
    
    print("Processing completed successfully!")


if __name__ == "__main__":
    main()