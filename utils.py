"""
Utility functions for SMS Spam Classifier
Helper functions for common operations
"""

import os
import sys


def check_file_exists(file_path):
    """
    Check if a file exists
    
    Args:
        file_path: Path to the file
        
    Returns:
        bool: True if file exists
    """
    return os.path.exists(file_path)


def ensure_files_exist(*files):
    """
    Ensure all required files exist
    
    Args:
        *files: Variable number of file paths
        
    Returns:
        bool: True if all files exist
    """
    for file_path in files:
        if not check_file_exists(file_path):
            print(f"Error: Required file '{file_path}' not found!")
            return False
    return True


def print_section(title):
    """
    Print a formatted section header
    
    Args:
        title: Section title
    """
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)


def get_user_choice(prompt, options):
    """
    Get user choice from options
    
    Args:
        prompt: Prompt message
        options: List of options
        
    Returns:
        Selected option
    """
    print(f"\n{prompt}")
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    
    while True:
        try:
            choice = int(input("\nEnter choice: "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")


def confirm(prompt):
    """
    Ask user for confirmation
    
    Args:
        prompt: Confirmation message
        
    Returns:
        bool: True if confirmed
    """
    response = input(f"{prompt} (y/n): ").lower().strip()
    return response in ['y', 'yes']


def clear_screen():
    """Clear the terminal screen"""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_progress(current, total, prefix='', suffix='', length=50):
    """
    Print a progress bar
    
    Args:
        current: Current progress
        total: Total steps
        prefix: Prefix text
        suffix: Suffix text
        length: Bar length
    """
    percent = current / total
    filled = int(length * percent)
    bar = '█' * filled + '-' * (length - filled)
    print(f'\r{prefix} |{bar}| {percent:.0%} {suffix}', end='', flush=True)
    if current == total:
        print()
