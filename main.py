#!/usr/bin/env python3
"""
Main entry point for YOLO Tracking System
"""

import argparse
import sys
from pipeline.processor import Pipeline
from config.settings import TARGET_COLOR, AVAILABLE_COLORS
from utils.logger import setup_loggers

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='YOLO Tracking System for Robot Control',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --color yellow      # Track yellow color
  python main.py --color red         # Track red color
  python main.py --help              # Show this help message

Available colors: red, green, blue, yellow, violet, orange, black, white
        """
    )
    
    parser.add_argument(
        '--color',
        type=str,
        default=TARGET_COLOR,
        choices=AVAILABLE_COLORS,
        help=f'Target color to track (default: {TARGET_COLOR})'
    )
    
    return parser.parse_args()

def main():
    """Main function"""
    # Parse command line arguments
    args = parse_arguments()
    
    # Setup loggers
    inference_logger, actions_logger = setup_loggers()
    
    # Create and run pipeline
    pipeline = Pipeline(
        target_color=args.color,
        inference_logger=inference_logger,
        actions_logger=actions_logger
    )
    
    try:
        pipeline.run()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        pipeline.cleanup()

if __name__ == "__main__":
    main()